# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import threading
import time
import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from sglang.srt.multimodal.modality import MultimodalInputFormat

from sglang_omni.models.fun_asr import encoder_service
from sglang_omni.models.fun_asr.encoder_service import (
    FunASRPreLMEncoderService,
    build_cache_namespace,
    expected_audio_tokens,
)
from sglang_omni.scheduling.stage_cache import StageCacheRegistry, stage_cache_scope

HIDDEN_SIZE = 4
NAMESPACE = "testns"
SERVICES: list[FunASRPreLMEncoderService] = []


@dataclass(frozen=True)
class NpuDevice:
    type: str = "npu"
    index: int = 1


NPU_DEVICE = NpuDevice()


@pytest.fixture(autouse=True)
def close_services() -> Iterator[None]:
    yield
    for service in SERVICES:
        service.close()
    SERVICES.clear()


class StubModel(torch.nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.audio_tower = torch.nn.Linear(2, 2).to(dtype)
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=HIDDEN_SIZE)
        )
        self.dtype = dtype
        self.encode_calls = 0
        self.fail = False
        self.fail_oom_once = False
        self.fail_multi_item = False
        self.encode_gate: threading.Event | None = None
        self.row_offset = 0
        self.encode_delay_s = 0.0
        self.grad_enabled_during_encode: bool | None = None

    def get_audio_feature(self, items):  # noqa: ANN001
        self.grad_enabled_during_encode = torch.is_grad_enabled()
        self.encode_calls += 1
        gate = self.encode_gate
        if gate is not None:
            self.encode_gate = None
            gate.wait(timeout=10)
        if self.encode_delay_s:
            time.sleep(self.encode_delay_s)
        if self.fail:
            raise RuntimeError("boom")
        if self.fail_oom_once:
            self.fail_oom_once = False
            raise torch.OutOfMemoryError("test encoder OOM")
        if self.fail_multi_item and len(items) > 1:
            raise RuntimeError("multi-item boom")
        parts = []
        for item in items:
            rows = expected_audio_tokens(item) + self.row_offset
            fill = float((getattr(item, "hash", None) or 0) % 97 + 1)
            parts.append(torch.full((rows, HIDDEN_SIZE), fill, dtype=self.dtype))
        return torch.cat(parts, dim=0)


def make_service(
    model: StubModel | None = None,
    *,
    cache_max_entries: int = 16,
    cache_max_bytes: int = 1 << 20,
) -> FunASRPreLMEncoderService:
    service = FunASRPreLMEncoderService(
        model or StubModel(),
        cache_namespace=NAMESPACE,
        cache_max_entries=cache_max_entries,
        cache_max_bytes=cache_max_bytes,
    )
    SERVICES.append(service)
    return service


def make_item(
    audio_hash: int | None,
    num_audio_tokens: int,
    *,
    with_feature: bool = True,
) -> MultimodalDataItem:
    return MultimodalDataItem(
        modality=Modality.AUDIO,
        hash=audio_hash,
        feature=torch.zeros(1, 560, 8) if with_feature else None,
        model_specific_data={
            "audio_fingerprint": str(audio_hash) if audio_hash is not None else None,
            "num_audio_tokens": num_audio_tokens,
        },
    )


def test_encode_attaches_lm_ready_embedding_and_clears_feature() -> None:
    model = StubModel()
    service = make_service(model)
    item = make_item(7, 3)

    service.encode_item(item)

    assert item.precomputed_embeddings.shape == (3, HIDDEN_SIZE)
    assert item.precomputed_embeddings.dtype == model.dtype
    assert (
        item.precomputed_embeddings.device
        == next(model.audio_tower.parameters()).device
    )
    assert item.feature is None
    assert item.format.name == "PRECOMPUTED_EMBEDDING"
    assert model.encode_calls == 1
    assert model.grad_enabled_during_encode is False
    assert service.stats()["misses"] == 1


def test_close_stops_worker() -> None:
    service = make_service()

    service.close()

    assert not service.thread.is_alive()


def test_batch_context_unwinds_inference_mode_when_stream_context_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = object.__new__(FunASRPreLMEncoderService)
    service.device = torch.device("cpu")
    service.stream = object()

    def fail_stream(stream):  # noqa: ANN001, ANN202
        raise RuntimeError("stream context failed")

    monkeypatch.setattr(torch.cuda, "stream", fail_stream)

    assert not torch.is_inference_mode_enabled()
    with pytest.raises(RuntimeError, match="stream context failed"):
        with service.batch_context():
            pass
    assert not torch.is_inference_mode_enabled()


def test_npu_batch_context_guards_the_selected_logical_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = object.__new__(FunASRPreLMEncoderService)
    service.device = NPU_DEVICE
    service.stream = None
    events: list[str] = []

    class DeviceModule:
        @contextlib.contextmanager
        def device(self, device: NpuDevice) -> Iterator[None]:
            assert device is NPU_DEVICE
            events.append("enter-device")
            yield
            events.append("exit-device")

    monkeypatch.setattr(torch, "get_device_module", lambda device: DeviceModule())

    with service.batch_context():
        assert torch.is_inference_mode_enabled()
        events.append("encode")

    assert events == ["enter-device", "encode", "exit-device"]
    assert not torch.is_inference_mode_enabled()


def test_unhashed_npu_result_is_synchronized_before_future_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = StubModel()
    service = make_service(model)
    service.device = NPU_DEVICE
    service.stream = None
    events: list[str] = []

    class CurrentStream:
        def synchronize(self) -> None:
            events.append("synchronize")

    class DeviceModule:
        @contextlib.contextmanager
        def device(self, device: NpuDevice) -> Iterator[None]:
            assert device is NPU_DEVICE
            yield

        def current_stream(self, device: NpuDevice) -> CurrentStream:
            assert device is NPU_DEVICE
            return CurrentStream()

    monkeypatch.setattr(torch, "get_device_module", lambda device: DeviceModule())
    original_to = torch.Tensor.to

    def transfer_to_device(
        tensor: torch.Tensor,
        device: NpuDevice | torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        if device is NPU_DEVICE:
            assert not non_blocking
            events.append("attach")
            return tensor
        else:
            return original_to(tensor, device, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "to", transfer_to_device)
    future = service.submit(make_item(None, 3))
    published = threading.Event()

    def publish(completed: concurrent.futures.Future[torch.Tensor]) -> None:
        assert completed.done()
        events.append("publish")
        published.set()

    future.add_done_callback(publish)

    result = future.result(timeout=5)

    assert result.shape == (3, HIDDEN_SIZE)
    assert published.wait(timeout=2)
    assert events == ["synchronize", "attach", "publish"]


def test_cached_npu_embedding_transfer_is_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = make_service()
    service.device = NPU_DEVICE
    item = make_item(81, 3)
    embedding = torch.ones(3, HIDDEN_SIZE)
    cache_key = service.cache_key(item)
    assert cache_key is not None
    service.cache.put(cache_key, embedding)
    transfers: list[bool] = []
    original_to = torch.Tensor.to

    def transfer_to_device(
        tensor: torch.Tensor,
        device: NpuDevice | torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        if device is NPU_DEVICE:
            transfers.append(non_blocking)
            return tensor
        else:
            return original_to(tensor, device, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "to", transfer_to_device)

    service.encode_item(item)

    assert transfers == [False]
    assert torch.equal(item.precomputed_embeddings, embedding)
    assert item.feature is None
    assert service.stats()["hits"] == 1


def test_cache_hit_skips_reencode() -> None:
    model = StubModel()
    registry = StageCacheRegistry()
    with stage_cache_scope(registry):
        service = make_service(model, cache_max_entries=1)

    first = make_item(11, 3)
    second = make_item(11, 3)
    service.encode_item(first)
    service.encode_item(second)

    assert model.encode_calls == 1
    assert torch.equal(first.precomputed_embeddings, second.precomputed_embeddings)
    assert second.feature is None
    assert service.stats()["hits"] == 1

    service.encode_item(make_item(12, 3))
    (counters,) = registry.cache_stats().values()
    assert counters == {
        "hits": 1,
        "misses": 2,
        "merged": 0,
        "evictions": 1,
        "entries": 1,
        "bytes": service.cache.current_bytes,
    }


def test_early_cache_lookup_retains_embedding_across_eviction() -> None:
    """A hit between validation and admission must survive another request's eviction."""
    model = StubModel()
    service = make_service(model, cache_max_entries=1)
    original = make_item(11, 3)
    service.encode_item(original)
    cached = service.get_cached_embedding("11", 3)
    assert cached is not None
    assert service.stats()["hits"] == 0
    service.encode_item(make_item(12, 3))
    assert service.get_cached_embedding("11", 3) is None
    resumed = make_item(11, 3, with_feature=False)
    service.attach_embedding(resumed, cached, cache_hit=True)
    assert torch.equal(resumed.precomputed_embeddings, original.precomputed_embeddings)
    assert resumed.format == MultimodalInputFormat.PRECOMPUTED_EMBEDDING
    assert model.encode_calls == 2
    assert service.stats()["hits"] == 1
    assert service.stats()["misses"] == 2


def test_early_cache_lookup_uses_namespace_and_validates_shape() -> None:
    """A waveform match alone must not bypass namespace or embedding validation."""
    service = make_service()
    service.cache.put("other:11", torch.ones(3, HIDDEN_SIZE))
    assert service.get_cached_embedding("11", 3) is None
    for invalid in (
        torch.zeros(4, HIDDEN_SIZE),
        torch.zeros(3, HIDDEN_SIZE + 1),
        torch.zeros(3, HIDDEN_SIZE, dtype=torch.float64),
        torch.zeros(HIDDEN_SIZE),
    ):
        service.cache.put(f"{NAMESPACE}:11", invalid)
        assert service.get_cached_embedding("11", 3) is None
        assert service.cache.get(f"{NAMESPACE}:11") is None
    assert service.stats()["hits"] == service.stats()["misses"] == 0


def test_concurrent_early_hits_count_once_per_consuming_request() -> None:
    """Concurrent early lookups must neither reencode nor double-count hits."""
    service = make_service()
    original = make_item(11, 3)
    service.encode_item(original)
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []
    outputs = [make_item(11, 3, with_feature=False) for _ in range(4)]

    def consume(item: MultimodalDataItem) -> None:
        try:
            cached = service.get_cached_embedding("11", 3)
            assert cached is not None
            barrier.wait(timeout=10)
            service.attach_embedding(item, cached, cache_hit=True)
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=consume, args=(item,)) for item in outputs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert not errors
    assert service.stats()["hits"] == 4
    assert service.stats()["misses"] == 1
    assert service.stats()["merged"] == 0
    for item in outputs:
        assert torch.equal(item.precomputed_embeddings, original.precomputed_embeddings)


def test_cache_key_prefers_full_waveform_fingerprint() -> None:
    model = StubModel()
    service = make_service(model)
    first = make_item(7, 3)
    second = make_item(7, 3)
    first.audio_fingerprint = "full-hash-a"
    second.audio_fingerprint = "full-hash-b"

    service.encode_item(first)
    service.encode_item(second)

    assert model.encode_calls == 2
    assert len(service.cache) == 2


def test_timed_out_requests_share_pending_audio_encode() -> None:
    """A caller timeout let a retry enqueue the same audio before the worker finished."""
    model = StubModel()
    release_encoder = threading.Event()
    model.encode_gate = release_encoder
    service = make_service(model)
    service.ENCODE_TIMEOUT_S = 0
    try:
        for _ in range(2):
            with pytest.raises(concurrent.futures.TimeoutError):
                service.encode_item(make_item(123, 3))
    finally:
        release_encoder.set()
        service.close()

    assert not service.thread.is_alive()
    assert service.stats()["items"] == 1
    assert not service.inflight


def test_concurrent_identical_requests_encode_once() -> None:
    model = StubModel()
    model.encode_delay_s = 0.05
    service = make_service(model)
    n_threads = 8
    barrier = threading.Barrier(n_threads)
    items = [make_item(123, 3) for _ in range(n_threads)]
    errors: list[BaseException] = []

    def worker(item: MultimodalDataItem) -> None:
        try:
            barrier.wait(timeout=10)
            service.encode_item(item)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(item,)) for item in items]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, errors
    assert model.encode_calls == 1
    for item in items:
        assert item.precomputed_embeddings.shape == (3, HIDDEN_SIZE)
        assert torch.equal(item.precomputed_embeddings, items[0].precomputed_embeddings)
    stats = service.stats()
    assert stats["merged"] + stats["hits"] == n_threads - 1


def test_stale_cache_miss_rechecks_before_starting_duplicate_encode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = StubModel()
    service = make_service(model)
    stale_miss = threading.Event()
    release_stale_reader = threading.Event()
    original_get = service.cache.get

    def controlled_get(key: str | None):  # noqa: ANN202
        cached = original_get(key)
        if (
            threading.current_thread().name == "stale-cache-reader"
            and not stale_miss.is_set()
        ):
            assert cached is None
            stale_miss.set()
            assert release_stale_reader.wait(timeout=10)
        return cached

    monkeypatch.setattr(service.cache, "get", controlled_get)
    follower_item = make_item(123, 3)
    errors: list[BaseException] = []

    def follower() -> None:
        try:
            service.encode_item(follower_item)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=follower, name="stale-cache-reader")
    thread.start()
    assert stale_miss.wait(timeout=10)

    leader_item = make_item(123, 3)
    service.encode_item(leader_item)
    release_stale_reader.set()
    thread.join(timeout=30)

    assert not thread.is_alive()
    assert not errors, errors
    assert model.encode_calls == 1
    assert torch.equal(
        leader_item.precomputed_embeddings,
        follower_item.precomputed_embeddings,
    )
    assert service.stats()["hits"] == 1


def test_concurrent_identical_requests_deduplicate_without_cache() -> None:
    model = StubModel()
    model.encode_delay_s = 0.05
    service = make_service(model, cache_max_entries=0)
    barrier = threading.Barrier(2)
    items = [make_item(123, 3) for _ in range(2)]
    errors: list[BaseException] = []

    def worker(item: MultimodalDataItem) -> None:
        try:
            barrier.wait(timeout=10)
            service.encode_item(item)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(item,)) for item in items]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, errors
    assert model.encode_calls == 1
    assert len(service.cache) == 0
    assert torch.equal(items[0].precomputed_embeddings, items[1].precomputed_embeddings)


def test_encode_failure_propagates_without_poisoning_cache() -> None:
    model = StubModel()
    model.fail = True
    model.encode_delay_s = 0.05
    service = make_service(model)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=10)
            service.encode_item(make_item(55, 3))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert len(errors) == 2
    assert all(isinstance(exc, RuntimeError) and "boom" in str(exc) for exc in errors)
    assert len(service.cache) == 0
    assert service.stats()["failed"] == 2

    model.fail = False
    item = make_item(55, 3)
    service.encode_item(item)
    assert item.precomputed_embeddings.shape == (3, HIDDEN_SIZE)


class FailingStream:
    def synchronize(self) -> None:
        raise torch.OutOfMemoryError("test encoder sync OOM")


class EncoderIntermediate:
    pass


def test_execute_batch_commits_item_state_only_after_stream_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = object.__new__(FunASRPreLMEncoderService)
    service.model = StubModel()
    service.stream = FailingStream()
    service.hidden_size = HIDDEN_SIZE
    service.dtype = torch.float32
    service.device = torch.device("cpu")
    monkeypatch.setattr(
        encoder_service.torch.cuda,
        "stream",
        lambda stream: contextlib.nullcontext(),
    )
    items = [make_item(701, 2), make_item(702, 3)]
    features = [item.feature for item in items]

    with pytest.raises(torch.OutOfMemoryError, match="test encoder sync OOM"):
        service.execute_batch(items)

    for item, feature in zip(items, features):
        assert item.feature is feature
        assert item.precomputed_embeddings is None
        assert item.format == MultimodalInputFormat.NORMAL


def test_singleton_oom_is_not_retried_and_next_request_succeeds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = StubModel()
    model.fail_oom_once = True
    service = make_service(model)
    failed_item = make_item(801, 3)
    healthy_item = make_item(802, 3)

    with pytest.raises(torch.OutOfMemoryError, match="test encoder OOM"):
        service.encode_item(failed_item)
    service.encode_item(healthy_item)

    assert model.encode_calls == 2
    assert failed_item.precomputed_embeddings is None
    assert failed_item.feature is not None
    assert healthy_item.precomputed_embeddings.shape == (3, HIDDEN_SIZE)
    assert healthy_item.feature is None
    assert all(record.exc_info is None for record in caplog.records)
    assert all(
        not any(isinstance(arg, BaseException) for arg in record.args)
        for record in caplog.records
    )


def test_oom_recovery_synchronizes_and_clears_selected_encoder_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = object.__new__(FunASRPreLMEncoderService)
    service.device = torch.device("cuda:7")
    cleanup_steps: list[str] = []
    selected_devices: list[torch.device] = []
    service.stream = SimpleNamespace(
        synchronize=lambda: cleanup_steps.append("synchronize")
    )

    def cuda_device(device: torch.device):  # noqa: ANN202
        selected_devices.append(device)
        return contextlib.nullcontext()

    monkeypatch.setattr(encoder_service.torch.cuda, "device", cuda_device)
    monkeypatch.setattr(
        encoder_service.torch.cuda,
        "empty_cache",
        lambda: cleanup_steps.append("empty_cache"),
    )

    service.recover_after_failure(torch.OutOfMemoryError("test encoder OOM"))

    assert cleanup_steps == ["synchronize", "empty_cache"]
    assert selected_devices == [torch.device("cuda:7")]


def test_non_oom_failure_is_detached_before_future_and_logging(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = make_service()
    retained_intermediates: list[weakref.ReferenceType[EncoderIntermediate]] = []

    def raise_non_oom(_items: list[object]) -> torch.Tensor:
        intermediate = EncoderIntermediate()
        retained_intermediates.append(weakref.ref(intermediate))
        raise ValueError("unexpected encoder shape")

    monkeypatch.setattr(service, "encode_batch", raise_non_oom)
    future = service.submit(object())

    failure = future.exception(timeout=2)
    assert isinstance(failure, ValueError)
    assert failure.__traceback__ is None
    assert failure.__cause__ is None
    assert failure.__context__ is None
    gc.collect()
    assert retained_intermediates[0]() is None
    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "Traceback (most recent call last):" in message
    assert "raise_non_oom" in message
    assert "ValueError: unexpected encoder shape" in message
    assert all(record.exc_info is None for record in caplog.records)
    assert all(
        not any(isinstance(arg, BaseException) for arg in record.args)
        for record in caplog.records
    )


@pytest.mark.parametrize("error_type", [ValueError, torch.OutOfMemoryError])
def test_failure_arguments_do_not_retain_tensors_in_future(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    service = make_service()
    retained_tensors: list[weakref.ReferenceType[torch.Tensor]] = []

    def raise_with_tensor(_items: list[object]) -> torch.Tensor:
        failed_tensor = torch.ones(1)
        retained_tensors.append(weakref.ref(failed_tensor))
        raise error_type("failed tensor", failed_tensor)

    monkeypatch.setattr(service, "encode_batch", raise_with_tensor)
    future = service.submit(object())

    failure = future.exception(timeout=2)
    assert isinstance(failure, error_type)
    assert all(not isinstance(arg, torch.Tensor) for arg in failure.args)
    gc.collect()
    assert retained_tensors[0]() is None


def test_batched_oom_recovers_before_per_item_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = make_service()
    service.max_batch_wait_s = 1.0
    calls: list[list[SimpleNamespace]] = []
    cleanup_steps: list[str] = []
    poisoned = False
    items = [make_item(None, 1), make_item(None, 1)]

    def encode_batch(batch: list[SimpleNamespace]) -> torch.Tensor:
        nonlocal poisoned
        calls.append(list(batch))
        if len(batch) > 1:
            poisoned = True
            raise torch.OutOfMemoryError("aggregate batch is too large")
        if poisoned:
            raise RuntimeError("allocator remained poisoned after OOM")
        return torch.ones(1, HIDDEN_SIZE)

    def recover(exc: Exception) -> None:
        nonlocal poisoned
        assert isinstance(exc, torch.OutOfMemoryError)
        cleanup_steps.append("recover")
        poisoned = False

    monkeypatch.setattr(service, "encode_batch", encode_batch)
    monkeypatch.setattr(service, "recover_after_failure", recover)
    futures = [service.submit(item) for item in items]
    results = [future.result(timeout=5) for future in futures]

    assert all(torch.equal(result, torch.ones(1, HIDDEN_SIZE)) for result in results)
    assert [len(batch) for batch in calls] == [2, 1, 1]
    assert calls[0][0] is items[0]
    assert calls[0][1] is items[1]
    assert calls[1][0] is items[0]
    assert calls[2][0] is items[1]
    assert cleanup_steps == ["recover"]
    assert service.stats()["batches"] == 2
    assert service.stats()["items"] == 2


def test_merged_follower_token_mismatch_raises_and_counts_failed() -> None:
    model = StubModel()
    model.encode_delay_s = 0.2
    service = make_service(model)
    leader_item = make_item(321, 3)
    follower_item = make_item(321, 5)
    errors: list[BaseException] = []

    def leader() -> None:
        try:
            service.encode_item(leader_item)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=leader)
    thread.start()
    deadline = time.monotonic() + 5
    while not service.inflight and time.monotonic() < deadline:
        time.sleep(0.005)
    assert service.inflight, "leader never registered in-flight"

    with pytest.raises(RuntimeError, match="returned an invalid"):
        service.encode_item(follower_item)
    thread.join(timeout=30)

    assert not errors, errors
    assert leader_item.precomputed_embeddings.shape == (3, HIDDEN_SIZE)
    assert follower_item.precomputed_embeddings is None
    stats = service.stats()
    assert stats["merged"] == 1
    assert stats["failed"] == 1


def test_multi_item_batch_failure_retries_per_item_and_counts_stats() -> None:
    model = StubModel()
    model.fail_multi_item = True
    gate = threading.Event()
    model.encode_gate = gate
    service = make_service(model)
    items = [make_item(31, 3), make_item(32, 3), make_item(33, 4)]
    errors: list[BaseException] = []

    def worker(item: MultimodalDataItem) -> None:
        try:
            service.encode_item(item)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(item,)) for item in items]
    for thread in threads:
        thread.start()
    # Note (Akazaakane): Queue every leader before releasing the gate so the
    # next drain exercises the multi-item retry path.
    deadline = time.monotonic() + 5
    while len(service.inflight) < 3 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(service.inflight) == 3, "items never queued"
    gate.set()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, errors
    for item in items:
        assert item.precomputed_embeddings.shape == (
            item.num_audio_tokens,
            HIDDEN_SIZE,
        )
    stats = service.stats()
    assert stats["failed"] == 0
    assert stats["items"] == 3
    assert stats["batches"] == 3
    assert model.encode_calls == 4
    assert len(service.cache) == 3


def test_eviction_under_byte_budget_triggers_reencode() -> None:
    model = StubModel()
    service = make_service(model, cache_max_bytes=100)

    for audio_hash in (1, 2, 3):
        service.encode_item(make_item(audio_hash, 3))
    assert model.encode_calls == 3
    assert service.cache.eviction_count >= 1
    assert len(service.cache) == 2

    service.encode_item(make_item(1, 3))
    assert model.encode_calls == 4


def test_invalid_cache_entry_is_evicted_and_reencoded() -> None:
    model = StubModel()
    service = make_service(model)
    probe = make_item(42, 3)
    service.encode_item(probe)
    assert model.encode_calls == 1
    key = service.cache_key(probe)

    for poison in (
        torch.zeros(5, HIDDEN_SIZE),
        torch.zeros(3, HIDDEN_SIZE + 1),
        torch.zeros(3, HIDDEN_SIZE, dtype=torch.float64),
    ):
        service.cache.put(key, poison)
        item = make_item(42, 3)
        service.encode_item(item)
        assert model.encode_calls == 2
        assert item.precomputed_embeddings.shape == (3, HIDDEN_SIZE)
        assert torch.equal(item.precomputed_embeddings, probe.precomputed_embeddings)
        model.encode_calls = 1


def test_invalid_cache_reader_preserves_a_valid_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = StubModel()
    service = make_service(model)
    item = make_item(42, 3)
    key = service.cache_key(item)
    service.cache.put(key, torch.zeros(2, HIDDEN_SIZE))
    stale_reader = threading.Event()
    release_reader = threading.Event()
    original_remove = service.cache.remove_if_same

    def controlled_remove(key, expected):  # noqa: ANN001, ANN202
        stale_reader.set()
        assert release_reader.wait(timeout=10)
        return original_remove(key, expected)

    monkeypatch.setattr(service.cache, "remove_if_same", controlled_remove)
    errors: list[BaseException] = []

    def encode() -> None:
        try:
            service.encode_item(item)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=encode)
    thread.start()
    assert stale_reader.wait(timeout=10)
    replacement = torch.full((3, HIDDEN_SIZE), 7.0)
    service.cache.put(key, replacement)
    release_reader.set()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert not errors, errors
    assert model.encode_calls == 0
    assert torch.equal(item.precomputed_embeddings, replacement)
    assert torch.equal(service.cache.get(key), replacement)


def test_token_count_mismatch_fails_loudly() -> None:
    model = StubModel()
    model.row_offset = 1
    service = make_service(model)
    item = make_item(9, 3)

    with pytest.raises(RuntimeError, match="!= expected rows"):
        service.encode_item(item)

    assert item.precomputed_embeddings is None
    assert len(service.cache) == 0


def test_missing_token_count_raises() -> None:
    service = make_service()
    item = MultimodalDataItem(modality=Modality.AUDIO, hash=1)

    with pytest.raises(RuntimeError, match="num_audio_tokens"):
        service.encode_item(item)


def test_item_without_fingerprint_encodes_without_caching() -> None:
    model = StubModel()
    service = make_service(model)

    first = make_item(1, 2)
    second = make_item(1, 2)
    first.audio_fingerprint = None
    second.audio_fingerprint = None
    service.encode_item(first)
    service.encode_item(second)

    assert model.encode_calls == 2
    assert first.feature is None
    assert first.precomputed_embeddings.shape == (2, HIDDEN_SIZE)
    assert len(service.cache) == 0


def test_build_cache_namespace_is_stable_and_scoped() -> None:
    model = StubModel()
    frontend = SimpleNamespace(
        feature_size=80,
        sampling_rate=16000,
        frame_length=25,
        frame_shift=10,
        num_frames_lfr=7,
        stride_lfr=6,
        window="hamming",
    )
    base = dict(
        model_path="FunAudioLLM/Fun-ASR-Nano-2512-hf",
        feature_extractor=frontend,
        mm_attention_backend=None,
    )

    namespace = build_cache_namespace(model, **base)
    assert namespace == build_cache_namespace(model, **base)
    assert namespace != build_cache_namespace(
        model, **{**base, "model_path": "other/revision"}
    )
    assert namespace != build_cache_namespace(
        model, **{**base, "mm_attention_backend": "triton_attn"}
    )
    assert namespace != build_cache_namespace(StubModel(dtype=torch.bfloat16), **base)
    for field, value in (("num_frames_lfr", 5), ("stride_lfr", 3)):
        changed_frontend = SimpleNamespace(**{**vars(frontend), field: value})
        assert namespace != build_cache_namespace(
            model, **{**base, "feature_extractor": changed_frontend}
        )
    changed_config = StubModel()
    changed_config.config = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=HIDDEN_SIZE), marker="other"
    )
    assert namespace != build_cache_namespace(changed_config, **base)
