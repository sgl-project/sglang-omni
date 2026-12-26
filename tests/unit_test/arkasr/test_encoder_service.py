# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import contextlib
import queue
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

import sglang_omni.models.arkasr.encoder_service as encoder_service
from sglang_omni.models.arkasr.encoder_service import (
    ArkasrPreLMEncoderService,
    build_cache_namespace,
    expected_audio_tokens,
)
from sglang_omni.scheduling.pre_lm_encoder import QueueEntry, QueueSignal
from sglang_omni.scheduling.stage_cache import StageCacheRegistry, stage_cache_scope

HIDDEN_SIZE = 4
NAMESPACE = "testns"
SERVICES: list[ArkasrPreLMEncoderService] = []


@pytest.fixture(autouse=True)
def close_services() -> Iterator[None]:
    yield
    for service in SERVICES:
        service.close()
    SERVICES.clear()


class StubModel(torch.nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        # ARK's model exposes the tower + adapter as audio_encoder.
        self.audio_encoder = torch.nn.Linear(2, 2).to(dtype)
        # ArkasrConfig subclasses Qwen2Config: hidden_size is top level.
        self.config = SimpleNamespace(hidden_size=HIDDEN_SIZE)
        self.dtype = dtype
        self.encode_calls = 0
        self.encode_batch_sizes: list[int] = []
        self.fail = False
        self.fail_oom = False
        self.fail_multi_item = False
        self.packed_3d_output = False
        self.encode_gate: threading.Event | None = None
        self.encode_started: threading.Event | None = None
        self.row_offset = 0
        self.encode_delay_s = 0.0
        self.grad_enabled_during_encode: bool | None = None

    def get_audio_feature(self, items):  # noqa: ANN001
        self.grad_enabled_during_encode = torch.is_grad_enabled()
        self.encode_calls += 1
        self.encode_batch_sizes.append(len(items))
        if self.encode_started is not None:
            self.encode_started.set()
        gate = self.encode_gate
        if gate is not None:
            self.encode_gate = None
            gate.wait(timeout=10)
        if self.encode_delay_s:
            time.sleep(self.encode_delay_s)
        if self.fail_oom:
            raise torch.OutOfMemoryError("encoder OOM")
        if self.fail:
            raise RuntimeError("boom")
        if self.fail_multi_item and len(items) > 1:
            raise RuntimeError("multi-item boom")
        parts = []
        for item in items:
            rows = expected_audio_tokens(item) + self.row_offset
            fill = float((getattr(item, "hash", None) or 0) % 97 + 1)
            parts.append(torch.full((rows, HIDDEN_SIZE), fill, dtype=self.dtype))
        # ARK's get_audio_feature concatenates each item's [tokens_i, hidden]
        # block in item order across its encoder microbatches, so the result is
        # already flat (A-PR4 #1411).
        packed = torch.cat(parts, dim=0)
        if self.packed_3d_output:
            return packed.unsqueeze(0)
        return packed


def make_service(
    model: StubModel | None = None,
    *,
    cache_max_entries: int = 16,
    cache_max_bytes: int = 1 << 20,
    max_batch_size: int = 8,
    max_queue_size: int = 0,
) -> ArkasrPreLMEncoderService:
    service = ArkasrPreLMEncoderService(
        model or StubModel(),
        cache_namespace=NAMESPACE,
        cache_max_entries=cache_max_entries,
        cache_max_bytes=cache_max_bytes,
        max_batch_size=max_batch_size,
        max_queue_size=max_queue_size,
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
        feature=torch.zeros(1, 128, 300) if with_feature else None,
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
        == next(model.audio_encoder.parameters()).device
    )
    assert item.feature is None
    assert item.format.name == "PRECOMPUTED_EMBEDDING"
    assert model.encode_calls == 1
    assert model.grad_enabled_during_encode is False
    assert service.stats()["misses"] == 1


def test_submit_returns_before_encoding_completes() -> None:
    model = StubModel()
    gate = threading.Event()
    model.encode_gate = gate
    service = make_service(model)
    item = make_item(7, 3)

    future = service.submit_item(item)

    assert not future.done()
    assert item.precomputed_embeddings is None
    gate.set()
    future.result(timeout=2)
    assert item.precomputed_embeddings.shape == (3, HIDDEN_SIZE)
    assert service.stats()["pending"] == 0


def test_async_submissions_form_full_batch_without_blocked_callers() -> None:
    model = StubModel()
    gate = threading.Event()
    encode_started = threading.Event()
    model.encode_gate = gate
    model.encode_started = encode_started
    service = make_service(model, max_batch_size=8)
    items = [make_item(audio_hash, 3) for audio_hash in range(9)]

    futures = [service.submit_item(items[0])]
    assert encode_started.wait(timeout=2)
    assert model.encode_calls == 1
    futures.extend(service.submit_item(item) for item in items[1:])
    gate.set()
    for future in futures:
        future.result(timeout=2)

    assert model.encode_batch_sizes == [1, 8]


def test_async_single_flight_completes_each_item_future() -> None:
    model = StubModel()
    gate = threading.Event()
    model.encode_gate = gate
    service = make_service(model)
    items = [make_item(123, 3) for _ in range(3)]

    futures = [service.submit_item(item) for item in items]
    assert all(not future.done() for future in futures)
    gate.set()
    for future in futures:
        future.result(timeout=2)

    assert model.encode_calls == 1
    assert service.stats()["merged"] == 2
    assert all(item.precomputed_embeddings is not None for item in items)


def test_bounded_queue_applies_backpressure_and_records_saturation() -> None:
    model = StubModel()
    gate = threading.Event()
    model.encode_gate = gate
    service = make_service(model, max_queue_size=1)
    futures = [service.submit_item(make_item(1, 3))]
    deadline = time.monotonic() + 2
    while model.encode_calls == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert model.encode_calls == 1
    futures.append(service.submit_item(make_item(2, 3)))
    submitted: list[concurrent.futures.Future[torch.Tensor]] = []

    # The worker is parked on item 1's gate, so item 2 fills the queue. Waiting
    # for a real queue.Full proves the submit reached the retry loop before the
    # gate opens.
    full_hits = threading.Event()
    original_put_nowait = service.queue.put_nowait

    def counting_put_nowait(
        entry: QueueEntry[MultimodalDataItem, torch.Tensor] | QueueSignal,
    ) -> None:
        try:
            original_put_nowait(entry)
        except queue.Full:
            full_hits.set()
            raise

    service.queue.put_nowait = counting_put_nowait

    def submit_third() -> None:
        submitted.append(service.submit_item(make_item(3, 3)))

    thread = threading.Thread(target=submit_third)
    thread.start()
    assert full_hits.wait(timeout=5)
    assert thread.is_alive()

    gate.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    for future in [*futures, *submitted]:
        future.result(timeout=2)
    stats = service.stats()
    assert stats["queue_full_waits"] == 1
    assert stats["queue_depth_max"] == 1


def test_close_stops_worker() -> None:
    service = make_service()

    service.close()

    assert not service.thread.is_alive()


def test_batch_context_unwinds_inference_mode_when_stream_context_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = object.__new__(ArkasrPreLMEncoderService)
    service.stream = SimpleNamespace(device=SimpleNamespace(type="npu"))
    device_module = MagicMock()
    device_module.stream.side_effect = RuntimeError("stream context failed")
    monkeypatch.setattr(torch, "get_device_module", lambda _device=None: device_module)

    assert not torch.is_inference_mode_enabled()
    with pytest.raises(RuntimeError, match="stream context failed"):
        with service.batch_context():
            pass
    assert not torch.is_inference_mode_enabled()
    device_module.stream.assert_called_once_with(service.stream)


def test_npu_service_streams_and_records_the_embedding_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    npu_device = SimpleNamespace(type="npu")
    reference = SimpleNamespace(device=npu_device, dtype=torch.float32)
    model = SimpleNamespace(
        audio_encoder=SimpleNamespace(parameters=lambda: iter((reference,))),
        config=SimpleNamespace(hidden_size=HIDDEN_SIZE),
    )
    private_stream = object()
    monkeypatch.setattr(
        encoder_service,
        "create_device_stream",
        lambda device: private_stream if device is npu_device else None,
    )

    service = make_service(model)

    assert service.stream is private_stream

    embedding = MagicMock()
    embedding.device = npu_device
    embedding.to.return_value = embedding
    consumer_stream = object()
    device_module = SimpleNamespace(
        default_stream=MagicMock(return_value=consumer_stream)
    )
    monkeypatch.setattr(torch, "get_device_module", lambda _device=None: device_module)
    item = make_item(7, 3)

    service.attach_embedding(item, embedding)

    device_module.default_stream.assert_called_once_with(npu_device)
    embedding.record_stream.assert_called_once_with(consumer_stream)
    assert item.precomputed_embeddings is embedding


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


def test_lookup_cached_embedding_returns_only_valid_entries() -> None:
    model = StubModel()
    service = make_service(model)
    item = make_item(11, 3)
    service.encode_item(item)

    cached = service.lookup_cached_embedding(item.audio_fingerprint, 3)

    assert cached is not None
    assert torch.equal(cached, item.precomputed_embeddings.cpu())
    stats = service.stats()
    assert stats["hits"] == 0
    assert stats["early_hits"] == 0

    second = make_item(11, 3, with_feature=False)
    service.submit_cached_item(second, cached).result(timeout=1)
    stats = service.stats()
    assert stats["hits"] == 1
    assert stats["early_hits"] == 1

    assert service.lookup_cached_embedding(item.audio_fingerprint, 4) is None
    assert len(service.cache) == 0


def test_submit_cached_item_preserves_submission_counters() -> None:
    model = StubModel()
    service = make_service(model)
    first = make_item(11, 3)
    service.encode_item(first)
    cached = service.lookup_cached_embedding(first.audio_fingerprint, 3)
    assert cached is not None
    second = make_item(11, 3, with_feature=False)

    future = service.submit_cached_item(second, cached)

    assert future.result(timeout=1) is cached
    assert second.precomputed_embeddings is not None
    assert second.feature is None
    stats = service.stats()
    assert stats["hits"] == 1
    assert stats["early_hits"] == 1
    assert stats["submitted"] == 2
    assert stats["pending"] == 0


def test_cached_attachment_oom_is_tracked_and_recovered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = StubModel()
    service = make_service(model)
    first = make_item(11, 3)
    service.encode_item(first)
    cached = service.lookup_cached_embedding(first.audio_fingerprint, 3)
    assert cached is not None
    recovered: list[Exception] = []

    def fail_attach(item: MultimodalDataItem, embedding: torch.Tensor) -> None:
        raise torch.OutOfMemoryError("cached attachment OOM")

    monkeypatch.setattr(service, "attach_embedding", fail_attach)
    monkeypatch.setattr(service, "recover_after_failure", recovered.append)

    future = service.submit_cached_item(make_item(11, 3, with_feature=False), cached)

    with pytest.raises(torch.OutOfMemoryError, match="cached attachment OOM"):
        future.result(timeout=1)
    stats = service.stats()
    assert stats["hits"] == 0
    assert stats["early_hits"] == 0
    assert stats["submitted"] == 2
    assert stats["failed"] == 1
    assert stats["pending"] == 0
    assert len(recovered) == 1
    assert isinstance(recovered[0], torch.OutOfMemoryError)


def test_late_cache_hit_attachment_oom_uses_failure_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = StubModel()
    service = make_service(model)
    first = make_item(11, 3)
    service.encode_item(first)
    recovered: list[Exception] = []

    monkeypatch.setattr(service, "lookup_cached_embedding", lambda *_args: None)

    def fail_attach(item: MultimodalDataItem, embedding: torch.Tensor) -> None:
        raise torch.OutOfMemoryError("late cache attachment OOM")

    monkeypatch.setattr(service, "attach_embedding", fail_attach)
    monkeypatch.setattr(service, "recover_after_failure", recovered.append)

    future = service.submit_item(make_item(11, 3))

    with pytest.raises(torch.OutOfMemoryError, match="late cache attachment OOM"):
        future.result(timeout=1)
    stats = service.stats()
    assert stats["hits"] == 0
    assert stats["early_hits"] == 0
    assert stats["submitted"] == 2
    assert stats["failed"] == 1
    assert stats["pending"] == 0
    assert len(recovered) == 1
    assert isinstance(recovered[0], torch.OutOfMemoryError)


def test_follower_attachment_oom_uses_failure_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = StubModel()
    encode_gate = threading.Event()
    model.encode_gate = encode_gate
    model.encode_started = threading.Event()
    service = make_service(model)
    leader_item = make_item(22, 3)
    follower_item = make_item(22, 3)
    original_attach = service.attach_embedding
    recovered: list[Exception] = []

    def attach(item: MultimodalDataItem, embedding: torch.Tensor) -> None:
        if item is follower_item:
            raise torch.OutOfMemoryError("follower attachment OOM")
        else:
            original_attach(item, embedding)

    monkeypatch.setattr(service, "attach_embedding", attach)
    monkeypatch.setattr(service, "recover_after_failure", recovered.append)

    leader = service.submit_item(leader_item)
    assert model.encode_started.wait(timeout=5)
    follower = service.submit_item(follower_item)
    accounting_finished = threading.Event()
    follower.add_done_callback(lambda completed: accounting_finished.set())
    encode_gate.set()

    assert leader.result(timeout=5) is not None
    with pytest.raises(torch.OutOfMemoryError, match="follower attachment OOM"):
        follower.result(timeout=5)
    assert accounting_finished.wait(timeout=1)
    stats = service.stats()
    assert stats["merged"] == 1
    assert stats["failed"] == 1
    assert stats["pending"] == 0
    assert len(recovered) == 1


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
    errors: list[Exception] = []

    def follower() -> None:
        try:
            service.encode_item(follower_item)
        except Exception as exc:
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
    errors: list[Exception] = []

    def worker(item: MultimodalDataItem) -> None:
        try:
            barrier.wait(timeout=10)
            service.encode_item(item)
        except Exception as exc:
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
    errors: list[Exception] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=10)
            service.encode_item(make_item(55, 3))
        except Exception as exc:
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


def test_oom_failure_detaches_traceback_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = StubModel()
    model.fail_oom = True
    service = make_service(model)
    empty_cache_calls: list[bool] = []
    device_module = SimpleNamespace(
        device=contextlib.nullcontext,
        empty_cache=lambda: empty_cache_calls.append(True),
    )
    monkeypatch.setattr(torch, "get_device_module", lambda _device=None: device_module)

    with pytest.raises(torch.OutOfMemoryError, match="encoder OOM") as excinfo:
        service.encode_item(make_item(77, 3))

    # the propagated exception must not pin encoder frames.
    assert excinfo.value.__traceback__ is not None  # pytest's own raise site
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None
    assert service.stats()["failed"] == 1
    assert empty_cache_calls == [True]

    model.fail_oom = False
    item = make_item(77, 3)
    service.encode_item(item)
    assert item.precomputed_embeddings.shape == (3, HIDDEN_SIZE)


def test_merged_follower_token_mismatch_raises_and_counts_failed() -> None:
    model = StubModel()
    model.encode_delay_s = 0.2
    service = make_service(model)
    leader_item = make_item(321, 3)
    follower_item = make_item(321, 5)
    errors: list[Exception] = []

    def leader() -> None:
        try:
            service.encode_item(leader_item)
        except Exception as exc:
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
    errors: list[Exception] = []

    def worker(item: MultimodalDataItem) -> None:
        try:
            service.encode_item(item)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(item,)) for item in items]
    for thread in threads:
        thread.start()
    # queue every leader before releasing the gate so the next drain exercises
    # the multi-item retry path.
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


def test_token_count_mismatch_fails_loudly() -> None:
    model = StubModel()
    model.row_offset = 1
    service = make_service(model)
    item = make_item(9, 3)

    with pytest.raises(RuntimeError, match="!= expected rows"):
        service.encode_item(item)

    assert item.precomputed_embeddings is None
    assert len(service.cache) == 0


def test_packed_3d_encoder_output_is_rejected() -> None:
    """ARK's get_audio_feature returns a flat [total_tokens, hidden] tensor.

    Unlike Qwen3-ASR (whose tower emits a packed [1, total, hidden]
    last_hidden_state), there is no unit batch dim to squeeze here -- A-PR4's
    batched encoder still flattens its microbatch outputs back to 2-D in item
    order. A 3-D result means the encoder contract changed and the split would
    be wrong, so fail loudly rather than mis-scatter rows into the LM.
    """
    model = StubModel()
    model.packed_3d_output = True
    service = make_service(model)
    item = make_item(8, 3)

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
        feature_size=128,
        sampling_rate=16000,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
        nb_max_frames=3000,
        padding_value=0.0,
    )
    base = dict(
        model_path="AutoArk-AI/ARK-ASR-3B",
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
    changed_frontend = SimpleNamespace(**{**vars(frontend), "hop_length": 320})
    assert namespace != build_cache_namespace(
        model, **{**base, "feature_extractor": changed_frontend}
    )
    changed_config = StubModel()
    changed_config.config = SimpleNamespace(hidden_size=HIDDEN_SIZE, marker="other")
    assert namespace != build_cache_namespace(changed_config, **base)


def test_build_cache_namespace_tracks_merge_factor() -> None:
    """merge_factor changes the adapter's frame merge and therefore the
    embedding, so it must re-key the cache. ArkasrConfig carries it in
    to_dict()."""
    base = dict(
        model_path="AutoArk-AI/ARK-ASR-3B",
        feature_extractor=SimpleNamespace(sampling_rate=16000),
        mm_attention_backend=None,
    )

    def make_model(merge_factor: int) -> StubModel:
        model = StubModel()
        model.config = SimpleNamespace(
            to_dict=lambda mf=merge_factor: {
                "hidden_size": HIDDEN_SIZE,
                "merge_factor": mf,
            }
        )
        return model

    assert build_cache_namespace(make_model(4), **base) != build_cache_namespace(
        make_model(2), **base
    )
