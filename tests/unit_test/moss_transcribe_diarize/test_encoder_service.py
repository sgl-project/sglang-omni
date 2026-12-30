# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import contextlib
import gc
import queue
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

from sglang_omni.models.moss_transcribe_diarize import encoder_service
from sglang_omni.models.moss_transcribe_diarize.encoder_service import (
    BatchedAudioEncoderService,
)
from sglang_omni.scheduling.pre_lm_encoder import QueueEntry
from sglang_omni.scheduling.stage_cache import StageOutputCache


def test_drain_batch_respects_gpu_microbatch_limit() -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.max_batch_size = 2
    service.queue = queue.Queue()
    entries = [
        QueueEntry(object(), concurrent.futures.Future())
        for _ in range(service.max_batch_size + 2)
    ]
    for entry in entries:
        service.queue.put(entry)

    assert service.drain_batch() == entries[:2]
    assert service.queue.qsize() == 2


def test_encoder_microbatch_limit_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_batch_size must be >= 1"):
        BatchedAudioEncoderService(object(), max_batch_size=0)


def test_encoder_service_uses_model_device_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    model = SimpleNamespace(
        whisper_encoder=SimpleNamespace(parameters=lambda: iter([parameter])),
        vq_adaptor=SimpleNamespace(parameters=lambda: iter([parameter])),
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=1)),
    )
    stream = SimpleNamespace()
    stream_devices: list[torch.device] = []

    def create_stream(device: torch.device) -> SimpleNamespace:
        stream_devices.append(device)
        return stream

    device_module = SimpleNamespace(Stream=create_stream)
    monkeypatch.setattr(
        encoder_service.torch,
        "get_device_module",
        lambda device: device_module,
    )
    monkeypatch.setattr(encoder_service, "has_device_streams", lambda device: True)
    monkeypatch.setattr(threading.Thread, "start", lambda thread: None)

    service = BatchedAudioEncoderService(model)

    assert service.device_module is device_module
    assert service.stream is stream
    assert stream_devices == [parameter.device]


class FailingStream:
    def synchronize(self) -> None:
        raise torch.OutOfMemoryError("test encoder OOM")


class EncoderIntermediate:
    pass


class StopWorker(BaseException):
    pass


def test_encode_batch_commits_item_state_only_after_stream_success() -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.stream = FailingStream()
    service.device_module = SimpleNamespace(
        stream=lambda stream: contextlib.nullcontext()
    )
    service.model = SimpleNamespace(
        get_audio_feature_uncached=lambda items, forward_batch: torch.ones(2, 3)
    )
    features = [torch.ones(1), torch.ones(1)]
    items = [
        MultimodalDataItem(
            modality=Modality.AUDIO,
            feature=feature,
            model_specific_data={"audio_feature_lengths": torch.tensor([1])},
        )
        for feature in features
    ]

    with pytest.raises(torch.OutOfMemoryError, match="test encoder OOM"):
        service.execute_batch(items)

    for item, feature in zip(items, features):
        assert item.feature is feature
        assert item.precomputed_embeddings is None


def test_singleton_oom_is_request_scoped_and_worker_processes_next_item(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.max_batch_size = 1
    service.queue = queue.Queue()
    service.worker_state_lock = threading.Lock()
    service.worker_error = None
    service.batch_count = 0
    service.item_count = 0
    service.device = "cuda:7"
    cleanup_steps: list[str] = []
    selected_devices: list[str] = []
    calls: list[list[object]] = []
    retained_intermediates: list[weakref.ReferenceType[EncoderIntermediate]] = []
    poisoned = False
    failed_item = MultimodalDataItem(modality=Modality.AUDIO, feature=object())
    healthy_item = MultimodalDataItem(modality=Modality.AUDIO, feature=object())
    stop_item = object()

    def execute_batch(items: list[object]) -> list[object]:
        nonlocal poisoned
        if items == [stop_item]:
            raise StopWorker
        calls.append(items)
        if items == [failed_item]:
            intermediate = EncoderIntermediate()
            retained_intermediates.append(weakref.ref(intermediate))
            poisoned = True
            raise torch.OutOfMemoryError("test encoder OOM")
        if poisoned:
            raise RuntimeError("allocator remained poisoned after OOM")
        items[0].precomputed_embeddings = object()
        items[0].feature = None
        return [items[0].precomputed_embeddings]

    def device_context(device: str) -> contextlib.AbstractContextManager:
        selected_devices.append(device)
        return contextlib.nullcontext()

    def empty_cache() -> None:
        nonlocal poisoned
        cleanup_steps.append("empty_cache")
        poisoned = False

    service.stream = SimpleNamespace(
        synchronize=lambda: cleanup_steps.append("synchronize")
    )
    service.device_module = SimpleNamespace(
        device=device_context,
        empty_cache=empty_cache,
    )
    monkeypatch.setattr(service, "execute_batch", execute_batch)

    def run_worker() -> None:
        try:
            service.worker()
        except StopWorker:
            pass

    service.thread = threading.Thread(target=run_worker, daemon=True)
    service.thread.start()

    try:
        with pytest.raises(torch.OutOfMemoryError, match="test encoder OOM"):
            service.encode_item(failed_item)
        service.encode_item(healthy_item)
    finally:
        service.queue.put(QueueEntry(stop_item, concurrent.futures.Future()))
        service.thread.join(timeout=1)

    gc.collect()
    assert not service.thread.is_alive()
    assert calls == [[failed_item], [healthy_item]]
    assert cleanup_steps == ["synchronize", "empty_cache"]
    assert selected_devices == ["cuda:7"]
    assert healthy_item.feature is None
    assert service.batch_count == 1
    assert service.item_count == 1
    assert retained_intermediates[0]() is None
    assert all(record.exc_info is None for record in caplog.records)
    assert all(
        not any(isinstance(arg, BaseException) for arg in record.args)
        for record in caplog.records
    )


def test_batched_oom_falls_back_to_per_item_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.batch_count = 0
    service.item_count = 0
    service.worker_state_lock = threading.Lock()
    service.worker_error = None
    service.device = "cuda:5"
    cleanup_steps: list[str] = []
    selected_devices: list[str] = []
    service.stream = SimpleNamespace(
        synchronize=lambda: cleanup_steps.append("synchronize")
    )
    poisoned = False
    calls: list[list[object]] = []
    items = [object(), object()]

    def execute_batch(batch: list[object]) -> list[object]:
        nonlocal poisoned
        calls.append(batch)
        if len(batch) > 1:
            poisoned = True
            raise torch.OutOfMemoryError("aggregate batch is too large")
        if poisoned:
            raise RuntimeError("allocator remained poisoned after OOM")
        return [object()]

    def device_context(device: str) -> contextlib.AbstractContextManager:
        selected_devices.append(device)
        return contextlib.nullcontext()

    def empty_cache() -> None:
        nonlocal poisoned
        cleanup_steps.append("empty_cache")
        poisoned = False

    service.device_module = SimpleNamespace(
        device=device_context,
        empty_cache=empty_cache,
    )
    monkeypatch.setattr(service, "execute_batch", execute_batch)
    entries = [QueueEntry(item, concurrent.futures.Future()) for item in items]
    batches = iter([(entries, False), ([], True)])
    service.next_batch = lambda: next(batches)

    service.worker()

    assert [entry.future.result() for entry in entries] == [None, None]
    assert calls == [items, [items[0]], [items[1]]]
    assert service.batch_count == 2
    assert cleanup_steps == ["synchronize", "empty_cache"]
    assert selected_devices == ["cuda:5"]
    assert service.item_count == 2


def test_non_oom_failure_logs_traceback_without_retaining_exception_state(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.worker_state_lock = threading.Lock()
    service.worker_error = None
    retained_intermediates: list[weakref.ReferenceType[EncoderIntermediate]] = []

    def raise_non_oom_encoder_failure(_items: list[object]) -> list[object]:
        intermediate = EncoderIntermediate()
        retained_intermediates.append(weakref.ref(intermediate))
        raise ValueError("unexpected encoder shape")

    monkeypatch.setattr(service, "execute_batch", raise_non_oom_encoder_failure)
    entry = QueueEntry(object(), concurrent.futures.Future())
    batches = iter([([entry], False), ([], True)])
    service.next_batch = lambda: next(batches)

    service.worker()

    failure = entry.future.exception()
    assert isinstance(failure, ValueError)
    assert failure.__traceback__ is None
    assert failure.__cause__ is None
    assert failure.__context__ is None

    gc.collect()
    assert retained_intermediates[0]() is None
    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "Traceback (most recent call last):" in message
    assert "raise_non_oom_encoder_failure" in message
    assert "ValueError: unexpected encoder shape" in message
    assert all(record.exc_info is None for record in caplog.records)
    assert all(
        not any(isinstance(arg, BaseException) for arg in record.args)
        for record in caplog.records
    )


def test_encode_item_rechecks_cache_after_preprocessing() -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.device = torch.device("cpu")
    service.dtype = torch.float32
    service.hidden_size = 3
    service.cache = StageOutputCache(max_size=4, max_bytes=1024, cache_device="cpu")
    cached = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    service.cache.put("fingerprint", cached)
    item = MultimodalDataItem(
        modality=Modality.AUDIO,
        hash=7,
        feature=object(),
        model_specific_data={
            "audio_fingerprint": "fingerprint",
            "audio_feature_lengths": torch.tensor([2]),
        },
    )
    service.submit = lambda item: pytest.fail("cached item must not be submitted")

    service.encode_item(item)

    assert torch.equal(item.precomputed_embeddings, cached)
    assert item.feature is None


@pytest.mark.parametrize(
    "cached",
    [
        torch.ones(3, 3),
        torch.ones(2, 4),
        torch.ones(2, 3, dtype=torch.float64),
    ],
)
def test_lookup_cached_embedding_evicts_invalid_entries(cached: torch.Tensor) -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.dtype = torch.float32
    service.hidden_size = 3
    service.cache = StageOutputCache(max_size=4, max_bytes=1024, cache_device="cpu")
    service.cache.put("fingerprint", cached)

    assert service.lookup_cached_embedding("fingerprint", 2) is None
    assert len(service.cache) == 0


def test_lookup_cached_embedding_returns_valid_entry() -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.dtype = torch.float32
    service.hidden_size = 3
    service.cache = StageOutputCache(max_size=4, max_bytes=1024, cache_device="cpu")
    cached = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    service.cache.put("fingerprint", cached)

    result = service.lookup_cached_embedding("fingerprint", 2)

    assert result is not None
    assert torch.equal(result, cached)


@pytest.mark.parametrize("max_batch_size", [1, 2])
def test_timed_out_item_is_not_encoded_or_cached(
    monkeypatch: pytest.MonkeyPatch, max_batch_size: int
) -> None:
    """An abandoned request still ran the encoder and populated the audio cache."""
    layer = torch.nn.Linear(3, 3)
    model = SimpleNamespace(
        whisper_encoder=layer,
        vq_adaptor=layer,
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=3)),
        get_audio_feature_uncached=lambda items, forward_batch: torch.cat(
            [item.feature for item in items]
        ),
    )
    with monkeypatch.context() as paused:
        paused.setattr(threading.Thread, "start", lambda thread: None)
        service = BatchedAudioEncoderService(model, max_batch_size=max_batch_size)
    expired, live = [
        MultimodalDataItem(
            modality=Modality.AUDIO,
            hash=key,
            feature=torch.full((1, 3), float(key)),
            model_specific_data={"audio_feature_lengths": torch.tensor([1])},
        )
        for key in (1, 2)
    ]
    service.ENCODE_TIMEOUT_S = 0
    with pytest.raises(TimeoutError):
        service.encode_item(expired)
    pending = service.submit(live)
    next_batch = service.next_batch
    service.next_batch = lambda: ([], True) if service.queue.empty() else next_batch()
    service.worker()

    assert pending.result(timeout=0) is None
    assert service.can_clear_cache()
    assert service.item_count == 1
    assert expired.precomputed_embeddings is None
    assert service.cache.get("1") is None
    assert torch.equal(live.precomputed_embeddings, torch.full((1, 3), 2.0))
    assert torch.equal(service.cache.get("2"), live.precomputed_embeddings)


def test_batch_failure_retries_moss_items_with_failure_isolation() -> None:
    service = object.__new__(BatchedAudioEncoderService)
    service.batch_count = 0
    service.item_count = 0
    service.worker_state_lock = threading.Lock()
    service.worker_error = None
    service.device = torch.device("cpu")
    service.cache = StageOutputCache(max_size=4, max_bytes=1024, cache_device="cpu")
    synchronized: list[None] = []
    service.stream = SimpleNamespace(synchronize=lambda: synchronized.append(None))

    good = MultimodalDataItem(
        modality=Modality.AUDIO,
        hash=1,
        feature=object(),
        model_specific_data={"audio_feature_lengths": torch.tensor([2]), "fail": False},
    )
    bad = MultimodalDataItem(
        modality=Modality.AUDIO,
        hash=2,
        feature=object(),
        model_specific_data={"audio_feature_lengths": torch.tensor([1]), "fail": True},
    )

    def encode(items, _unused):  # noqa: ANN001, ANN202
        if len(items) > 1:
            raise RuntimeError("batch failed")
        if items[0].fail:
            raise RuntimeError("item failed")
        rows = int(items[0].audio_feature_lengths.sum())
        return torch.ones(rows, 3)

    service.model = SimpleNamespace(get_audio_feature_uncached=encode)
    service.batch_context = contextlib.nullcontext
    good_entry = QueueEntry(good, concurrent.futures.Future())
    bad_entry = QueueEntry(bad, concurrent.futures.Future())
    batches = iter([([good_entry, bad_entry], False), ([], True)])
    service.next_batch = lambda: next(batches)

    service.worker()

    assert good_entry.future.result(timeout=0) is None
    with pytest.raises(RuntimeError, match="item failed"):
        bad_entry.future.result(timeout=0)
    assert good.precomputed_embeddings.shape == (2, 3)
    assert good.feature is None
    assert bad.precomputed_embeddings is None
    assert torch.equal(service.cache.get("1"), good.precomputed_embeddings)
    assert service.cache.get("2") is None
    assert len(synchronized) == 1
