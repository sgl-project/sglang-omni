from __future__ import annotations

import concurrent.futures
import json
import logging
import queue as _queue_mod
import threading
import time
import typing
from copy import copy
from dataclasses import asdict, dataclass
from typing import Generic

import torch
from typing_extensions import TypeVar

from sglang_omni.scheduling.stage_cache import StageOutputCache

logger = logging.getLogger(__name__)
InputT = TypeVar("InputT")
ArtifactT = TypeVar("ArtifactT")
StoredT = TypeVar("StoredT")
RawInputT = TypeVar("RawInputT", default=object)


@dataclass(frozen=True)
class ReferenceEncodeKey:
    model_id: str
    model_revision: str
    encoder_id: str
    encoder_config_hash: str
    artifact_kind: str
    input_key: str
    options_key: str = ""

    def to_string(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


class ReferenceEncodeHook(Generic[InputT, ArtifactT, StoredT, RawInputT]):
    def normalize_input(self, raw_input: RawInputT) -> InputT:
        raise NotImplementedError

    def cache_key(self, item: InputT) -> ReferenceEncodeKey | None:
        raise NotImplementedError

    def encode_one(self, item: InputT) -> ArtifactT:
        raise NotImplementedError

    def store_artifact(self, artifact: ArtifactT) -> StoredT:
        raise NotImplementedError

    def load_artifact(self, stored: StoredT) -> ArtifactT:
        raise NotImplementedError

    def revalidate(self, item: InputT, key: ReferenceEncodeKey) -> bool:
        return True

    def can_encode_batch(self) -> bool:
        return False

    def encode_batch(self, items: list[InputT]) -> list[ArtifactT]:
        return [self.encode_one(item) for item in items]


class KeyedReferenceEncodeHook(
    ReferenceEncodeHook[InputT, ArtifactT, StoredT, RawInputT]
):
    """Defaults for hooks with structured identity and option keys."""

    model_id: str
    model_revision: str
    encoder_id: str
    encoder_config_hash: str
    artifact_kind: str

    def normalize_input(self, raw_input: RawInputT) -> InputT:
        # note (0xtoward): Default identity fallback keeps RawInputT == InputT hooks working.
        return typing.cast(InputT, raw_input)  # noqa: TID251

    def input_key(self, item: InputT) -> str | None:
        raise NotImplementedError

    def options_key(self, item: InputT) -> str:
        return ""

    def cache_key(self, item: InputT) -> ReferenceEncodeKey | None:
        input_key = self.input_key(item)
        if input_key is None:
            return None
        else:
            pass
        return ReferenceEncodeKey(
            model_id=self.model_id,
            model_revision=self.model_revision,
            encoder_id=self.encoder_id,
            encoder_config_hash=self.encoder_config_hash,
            artifact_kind=self.artifact_kind,
            input_key=input_key,
            options_key=self.options_key(item),
        )

    def revalidate(self, item: InputT, key: ReferenceEncodeKey) -> bool:
        return (
            self.input_key(item) == key.input_key
            and self.options_key(item) == key.options_key
        )


class TensorReferenceEncodeHook(
    KeyedReferenceEncodeHook[InputT, torch.Tensor, torch.Tensor, RawInputT]
):
    """Defaults for reference encoders that cache CPU tensor artifacts."""

    storage_dtype: torch.dtype | None = None
    output_dtype: torch.dtype | None = None

    def store_artifact(self, artifact: torch.Tensor) -> torch.Tensor:
        return artifact.detach().to(device="cpu", dtype=self.storage_dtype, copy=True)

    def load_artifact(self, stored: torch.Tensor) -> torch.Tensor:
        return stored.detach().to(dtype=self.output_dtype, copy=True)


def fresh_exception(exception: BaseException) -> BaseException:
    """Copy an exception chain without retaining any traceback frames."""
    pending = [exception]
    copies: dict[int, tuple[BaseException, BaseException]] = {}
    while pending:
        original = pending[-1]
        original_id = id(original)
        if original_id in copies:
            pending.pop()
            continue
        else:
            pass
        if isinstance(original, BaseExceptionGroup):
            uncopied_members = [
                member for member in original.exceptions if id(member) not in copies
            ]
            if uncopied_members:
                pending.extend(uncopied_members)
                continue
            else:
                pass
        else:
            pass
        pending.pop()
        try:
            if isinstance(original, BaseExceptionGroup):
                fresh = original.derive(
                    [copies[id(member)][1] for member in original.exceptions]
                )
            else:
                fresh = copy(original)
        except Exception:
            fresh = RuntimeError(str(original))
        if fresh is original:
            fresh = RuntimeError(str(original))
        else:
            pass
        notes = getattr(original, "__notes__", None)
        if notes is not None:
            fresh.__notes__ = list(notes)
        else:
            pass
        fresh.__traceback__ = None
        copies[original_id] = (original, fresh)
        pending.extend(
            related
            for related in (original.__cause__, original.__context__)
            if related is not None
        )

    for original, fresh in copies.values():
        cause = original.__cause__
        context = original.__context__
        fresh.__cause__ = copies[id(cause)][1] if cause is not None else None
        fresh.__context__ = copies[id(context)][1] if context is not None else None
        fresh.__suppress_context__ = original.__suppress_context__
    return copies[id(exception)][1]


class ReferenceEncodeService(Generic[InputT, ArtifactT, StoredT, RawInputT]):
    LOG_INTERVAL_S = 60.0

    def __init__(
        self,
        hook: ReferenceEncodeHook[InputT, ArtifactT, StoredT, RawInputT],
        *,
        max_items: int | None = 256,
        max_bytes: int | None = 64 * 1024 * 1024,
        timeout_s: float = 130.0,
        log_prefix: str | None = None,
        max_batch_size: int = 1,
        max_batch_wait_ms: float = 0.0,
        batch_worker_name: str = "reference-encode-batch",
    ) -> None:
        if max_items is not None and max_items < 1:
            raise ValueError(f"max_items must be >= 1, got {max_items}")
        else:
            pass
        if max_bytes is not None and max_bytes < 1:
            raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
        else:
            pass
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        else:
            pass
        if max_batch_wait_ms < 0:
            raise ValueError(f"max_batch_wait_ms must be >= 0, got {max_batch_wait_ms}")
        else:
            pass
        self._hook = hook  # noqa: leading-underscore
        self.timeout_s = float(timeout_s)
        self.log_prefix = log_prefix
        self.lock = threading.Lock()
        self.inflight: dict[str, concurrent.futures.Future[StoredT]] = {}
        self.active_uncacheable_encodes: int = 0
        self.pending_batch_encodes: set[concurrent.futures.Future[ArtifactT]] = set()
        self.batch_queue_closed: bool = False
        self.cache = StageOutputCache(
            max_size=max_items,
            max_bytes=max_bytes,
            name="reference_encodings",
            counter_source=self.stats,
            can_clear=self.can_clear_cache,
        )
        self.hits = 0
        self.misses = 0
        self.merged = 0
        self.failed = 0
        self.uncacheable = 0
        self.batches = 0
        self.batched_items = 0
        self.last_log_time = 0.0
        self.max_batch_size = int(max_batch_size)
        self.max_batch_wait_s = float(max_batch_wait_ms) / 1000.0
        self.batching = self.max_batch_size > 1 and bool(hook.can_encode_batch())
        self.batch_queue: (
            _queue_mod.Queue[tuple[InputT, concurrent.futures.Future[ArtifactT]] | None]
            | None
        ) = None
        self.batch_thread: threading.Thread | None = None
        if self.batching:
            self.batch_queue = _queue_mod.Queue()
            self.batch_thread = threading.Thread(
                target=self.batch_worker, name=batch_worker_name, daemon=True
            )
            self.batch_thread.start()
        else:
            pass

    @property
    def hook(self) -> ReferenceEncodeHook[InputT, ArtifactT, StoredT, RawInputT]:
        return self._hook  # noqa: leading-underscore

    @property
    def batching_enabled(self) -> bool:
        return self.batching

    def can_clear_cache(self) -> bool:
        """Allow a flush only after callers and their queued encodes have settled."""
        with self.lock:
            return not (
                self.inflight
                or self.active_uncacheable_encodes
                or self.pending_batch_encodes
            )

    def close(self) -> None:
        if self.batch_queue is not None:
            self.batch_queue.put(None)
        else:
            pass
        thread = self.batch_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        else:
            pass
        close = getattr(self._hook, "close", None)  # noqa: leading-underscore
        if callable(close):
            close()
        else:
            pass

    def enqueue_reference(
        self, reference: InputT
    ) -> concurrent.futures.Future[ArtifactT]:
        """Queue a reference under the service lock. Its worker may outlive the caller."""
        assert self.batch_queue is not None
        if self.batch_queue_closed:
            raise RuntimeError("reference encode service is shutting down")
        else:
            pass
        future: concurrent.futures.Future[ArtifactT] = concurrent.futures.Future()
        self.pending_batch_encodes.add(future)
        future.add_done_callback(self.finish_batch_encode)
        self.batch_queue.put((reference, future))
        return future

    def finish_batch_encode(self, future: concurrent.futures.Future[ArtifactT]) -> None:
        with self.lock:
            self.pending_batch_encodes.remove(future)

    def encode_leader(self, item: InputT) -> ArtifactT:
        if self.batch_queue is None:
            return self._hook.encode_one(item)  # noqa: leading-underscore
        else:
            pass
        with self.lock:
            future = self.enqueue_reference(item)
        return future.result(timeout=self.timeout_s)

    def drain_batch(
        self,
    ) -> tuple[list[tuple[InputT, concurrent.futures.Future[ArtifactT]]], bool]:
        assert self.batch_queue is not None
        first = self.batch_queue.get()
        if first is None:
            return ([], True)
        else:
            pass
        batch = [first]
        deadline = time.monotonic() + self.max_batch_wait_s
        while len(batch) < self.max_batch_size:
            try:
                entry = self.batch_queue.get_nowait()
            except _queue_mod.Empty:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                else:
                    pass
                try:
                    entry = self.batch_queue.get(timeout=remaining)
                except _queue_mod.Empty:
                    break
            if entry is None:
                return (batch, True)
            else:
                pass
            batch.append(entry)
        return (batch, False)

    def batch_worker(self) -> None:
        while True:
            try:
                batch, stopping = self.drain_batch()
            except Exception:
                logger.exception("reference encode batch worker: drain failed")
                continue
            if batch:
                self.complete_batch(batch)
                # note (shichangs): the next drain can block indefinitely while the futures still own the raw artifacts.
                del batch
            else:
                pass
            if stopping:
                # note (shichangs): A future queued after the final drain would keep the cache busy forever.
                with self.lock:
                    self.batch_queue_closed = True
                self.drain_pending_on_shutdown()
                return
            else:
                pass

    def complete_batch(
        self, batch: list[tuple[InputT, concurrent.futures.Future[ArtifactT]]]
    ) -> None:
        try:
            results = self.encode_batch([item for item, _ in batch])
        except BaseException as exc:
            logger.exception("reference encode batch worker: encode failed")
            results = [fresh_exception(exc) for _ in batch]
        for (_, future), outcome in zip(batch, results):
            if future.cancelled():
                continue
            elif isinstance(outcome, BaseException):
                future.set_exception(outcome)
            else:
                future.set_result(outcome)

    def drain_pending_on_shutdown(self) -> None:
        """Fail queued waiters instead of leaving them to time out."""
        if self.batch_queue is None:
            return
        else:
            pass
        while True:
            try:
                entry = self.batch_queue.get_nowait()
            except _queue_mod.Empty:
                return
            if entry is None:
                continue
            else:
                pass
            _, future = entry
            if not future.cancelled():
                future.set_exception(
                    RuntimeError("reference encode service is shutting down")
                )
            else:
                pass

    def encode_batch(self, items: list[InputT]) -> list[ArtifactT | BaseException]:
        """Encode a drained batch, falling back to per-item encodes on failure."""
        try:
            artifacts = self._hook.encode_batch(items)  # noqa: leading-underscore
            if len(artifacts) != len(items):
                raise RuntimeError(
                    f"encode_batch returned {len(artifacts)} artifacts for {len(items)} items"
                )
            else:
                pass
            with self.lock:
                self.batches += 1
                self.batched_items += len(items)
            return list(artifacts)
        except Exception:
            logger.exception(
                "%s batched reference encode failed; retrying per item",
                self.log_prefix or "reference encode",
            )
        results: list[ArtifactT | BaseException] = []
        for item in items:
            try:
                results.append(self._hook.encode_one(item))  # noqa: leading-underscore
            except Exception as exc:
                # note (shichangs): The retry traceback points back to this frame and its successful results.
                results.append(fresh_exception(exc))
        return results

    def get_or_encode(
        self, raw_input: RawInputT, *, desc: str | None = None
    ) -> ArtifactT:
        item = self._hook.normalize_input(raw_input)  # noqa: leading-underscore
        key = self._hook.cache_key(item)  # noqa: leading-underscore
        if key is None:
            with self.lock:
                self.uncacheable += 1
                self.active_uncacheable_encodes += 1
            try:
                return self.encode_leader(item)
            except BaseException as exc:
                self.add_exception_note(exc, desc)
                with self.lock:
                    self.failed += 1
                raise
            finally:
                with self.lock:
                    self.active_uncacheable_encodes -= 1
        else:
            pass
        cache_key = key.to_string()
        leader_fut: concurrent.futures.Future[StoredT] | None = None
        follower_fut: concurrent.futures.Future[StoredT] | None = None
        stored: StoredT | None = None
        with self.lock:
            stored = self.cache.get(cache_key)
            if stored is not None:
                self.hits += 1
            elif cache_key in self.inflight:
                self.merged += 1
                follower_fut = self.inflight[cache_key]
            else:
                self.misses += 1
                leader_fut = concurrent.futures.Future()
                self.inflight[cache_key] = leader_fut
        if stored is not None:
            self.maybe_log()
            return self._hook.load_artifact(stored)  # noqa: leading-underscore
        else:
            pass
        if follower_fut is not None:
            try:
                shared_exception = follower_fut.exception(timeout=self.timeout_s)
            except concurrent.futures.TimeoutError as exc:
                self.add_exception_note(exc, desc)
                raise
            if shared_exception is not None:
                caller_exception = fresh_exception(shared_exception)
                self.add_exception_note(caller_exception, desc)
                encoder_context = caller_exception.__context__
                try:
                    raise caller_exception
                finally:
                    # note (Gavin-Meng): Raising inside a waiter's handler can replace the encoder context.
                    if encoder_context is not None:
                        caller_exception.__context__ = encoder_context
                    else:
                        pass
            else:
                pass
            stored = follower_fut.result()
            return self._hook.load_artifact(stored)  # noqa: leading-underscore
        else:
            pass
        assert leader_fut is not None
        try:
            artifact = self.encode_leader(item)
            stored = self._hook.store_artifact(artifact)  # noqa: leading-underscore
            should_cache = self._hook.revalidate(item, key)  # noqa: leading-underscore
            with self.lock:
                if should_cache:
                    self.cache.put(cache_key, stored)
                else:
                    pass
                self.inflight.pop(cache_key, None)
        except BaseException as exc:
            shared_exception = fresh_exception(exc)
            self.add_exception_note(exc, desc)
            with self.lock:
                self.inflight.pop(cache_key, None)
                self.failed += 1
            leader_fut.set_exception(shared_exception)
            raise
        leader_fut.set_result(stored)
        self.maybe_log()
        return self._hook.load_artifact(stored)  # noqa: leading-underscore

    def is_cached(self, raw_input: RawInputT) -> bool:
        """Whether an entry holds this input now, without counting a hit or a miss."""
        key = self.hook.cache_key(self.hook.normalize_input(raw_input))
        return key is not None and self.cache.get(key.to_string()) is not None

    def stats(self) -> dict[str, int]:
        with self.lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "merged": self.merged,
                "entries": len(self.cache),
                "bytes": self.cache.current_bytes,
                "evictions": self.cache.eviction_count,
                "failed": self.failed,
                "uncacheable": self.uncacheable,
                "batches": self.batches,
                "batched_items": self.batched_items,
            }

    @staticmethod
    def add_exception_note(exc: BaseException, desc: str | None) -> None:
        if not desc:
            return
        else:
            pass
        add_note = getattr(exc, "add_note", None)
        if callable(add_note):
            add_note(f"Reference encode context: {desc}")
        else:
            pass

    def maybe_log(self) -> None:
        if self.log_prefix is None:
            return
        else:
            pass
        now = time.monotonic()
        if now - self.last_log_time < self.LOG_INTERVAL_S:
            return
        else:
            pass
        with self.lock:
            if now - self.last_log_time < self.LOG_INTERVAL_S:
                return
            else:
                pass
            self.last_log_time = now
            stats = {
                "hits": self.hits,
                "misses": self.misses,
                "merged": self.merged,
                "entries": len(self.cache),
                "bytes": self.cache.current_bytes,
                "evictions": self.cache.eviction_count,
                "failed": self.failed,
                "uncacheable": self.uncacheable,
                "batches": self.batches,
                "batched_items": self.batched_items,
            }
        logger.info("%s reference encode stats: %s", self.log_prefix, stats)
