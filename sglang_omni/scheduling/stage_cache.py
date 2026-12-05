# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Generator, Generic, Protocol
from weakref import WeakKeyDictionary, WeakMethod

import torch
from typing_extensions import TypedDict, TypeVar

logger = logging.getLogger(__name__)


class StageCacheStats(TypedDict):
    """Lifetime counters and current occupancy. Unavailable values are null."""

    hits: int | None
    misses: int | None
    merged: int | None
    evictions: int | None
    entries: int
    bytes: int | None


class CacheCounterSource(Protocol):
    def __call__(self) -> Mapping[str, int | float]: ...


class RegisteredStageCache(Protocol):
    def clear(self) -> bool | None:
        """Drop cached values, returning False if active work owns them."""

    def cache_stats(self) -> StageCacheStats:
        """Read a snapshot of the cache."""


class StageCacheRegistry:
    """Track caches without extending their lifetime."""

    def __init__(self) -> None:
        self.caches: WeakKeyDictionary[RegisteredStageCache, str] = WeakKeyDictionary()
        self.next_cache_id: int = 1
        self.lock: threading.Lock = threading.Lock()

    def register(self, cache: RegisteredStageCache, name: str | None = None) -> None:
        with self.lock:
            if cache not in self.caches:
                cache_name = name or type(cache).__name__
                self.caches[cache] = f"{cache_name}:{self.next_cache_id}"
                self.next_cache_id += 1
            else:
                pass

    def busy_cache_ids(self) -> list[str]:
        """Return registry IDs of live caches that cannot be cleared right now."""
        with self.lock:
            caches = list(self.caches.items())
        busy: list[str] = []
        for cache, cache_id in caches:
            can_clear = getattr(cache, "can_clear", None)
            if callable(can_clear) and can_clear() is False:
                busy.append(cache_id)
            else:
                pass
        return sorted(busy)

    def clear(self) -> list[str]:
        """Clear live caches and return the registry IDs of any that refused."""
        with self.lock:
            caches = list(self.caches.items())
        return sorted(cache_id for cache, cache_id in caches if cache.clear() is False)

    def clear_before_deadline(
        self,
        deadline: float | None = None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[str], bool]:
        """Clear live caches while deadline and cancel_event permit.

        Returns ``(busy_cache_ids, stopped_early)`` where ``stopped_early`` is
        True if the deadline expired or ``cancel_event`` was set before every
        registered cache could be cleared.
        """
        if (cancel_event is not None and cancel_event.is_set()) or (
            deadline is not None and time.monotonic() > deadline
        ):
            return ([], True)
        else:
            pass
        with self.lock:
            caches = list(self.caches.items())
        busy: list[str] = []
        for cache, cache_id in caches:
            if (cancel_event is not None and cancel_event.is_set()) or (
                deadline is not None and time.monotonic() > deadline
            ):
                return (sorted(busy), True)
            else:
                pass
            bounded_clear = getattr(cache, "clear_before_deadline", None)
            if callable(bounded_clear):
                cleared_ok, stopped_early = bounded_clear(
                    deadline, cancel_event=cancel_event
                )
                if stopped_early:
                    return (sorted(busy), True)
                elif cleared_ok is False:
                    busy.append(cache_id)
                else:
                    pass
            elif cache.clear() is False:
                busy.append(cache_id)
            else:
                pass
        return (sorted(busy), False)

    def cache_stats(self) -> dict[str, StageCacheStats]:
        """Read live caches keyed by stable, registry-local cache IDs."""
        with self.lock:
            caches = list(self.caches.items())
        return {cache_id: cache.cache_stats() for cache, cache_id in caches}


PROCESS_STAGE_CACHES = StageCacheRegistry()
STAGE_CACHE_REGISTRY: ContextVar[StageCacheRegistry] = ContextVar(
    "stage_cache_registry", default=PROCESS_STAGE_CACHES
)


@contextmanager
def stage_cache_scope(registry: StageCacheRegistry) -> Generator[None, None, None]:
    """Associate cache construction with the stage that owns this scope."""
    token = STAGE_CACHE_REGISTRY.set(registry)
    try:
        yield
    finally:
        STAGE_CACHE_REGISTRY.reset(token)


def register_stage_cache(cache: RegisteredStageCache, name: str | None = None) -> None:
    STAGE_CACHE_REGISTRY.get().register(cache, name)


@dataclass
class CacheEntry:
    data: object
    size_bytes: int


def is_view_of_larger_storage(value: torch.Tensor) -> bool:
    return value.untyped_storage().nbytes() > value.numel() * value.element_size()


def to_pinned_host(value: torch.Tensor) -> torch.Tensor:
    if value.is_pinned() and not is_view_of_larger_storage(value):
        return value
    else:
        pass
    host = torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=True)
    host.copy_(value, non_blocking=False)
    return host


def detach_value(
    value: object, *, device: torch.device | None, pin_memory: bool = False
) -> object:
    if isinstance(value, torch.Tensor):
        value = value.detach()
        if device is not None:
            if pin_memory and device.type == "cpu":
                try:
                    return to_pinned_host(value)
                except RuntimeError as exc:
                    logger.warning(
                        "StageOutputCache pinned host copy failed (%s); "
                        "falling back to pageable memory for this entry",
                        exc,
                    )
            else:
                pass
            value = value.to(device=device)
        else:
            pass
        # note (ratish): a view keeps its whole storage alive, such as a received transfer buffer or a batch output, while the budget counts only the view's bytes, so an admitted view is copied out.
        if is_view_of_larger_storage(value):
            return value.clone()
        else:
            return value
    else:
        pass
    if isinstance(value, dict):
        return {
            key: detach_value(item, device=device, pin_memory=pin_memory)
            for key, item in value.items()
        }
    else:
        pass
    if isinstance(value, (list, tuple)):
        return type(value)(
            detach_value(item, device=device, pin_memory=pin_memory) for item in value
        )
    else:
        pass
    return value


def value_size_bytes(value: object) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    else:
        pass
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    else:
        pass
    if isinstance(value, dict):
        return sum(value_size_bytes(item) for item in value.values())
    else:
        pass
    if isinstance(value, (list, tuple)):
        return sum(value_size_bytes(item) for item in value)
    else:
        pass
    return 0


CacheInput = TypeVar("CacheInput", default=object)


class StageOutputCache(Generic[CacheInput]):
    """Small in-memory LRU cache for non-AR stage outputs."""

    def __init__(
        self,
        max_size: int | None = None,
        max_bytes: int | None = None,
        cache_device: torch.device | str | None = None,
        size_fn: Callable[[CacheInput], int] | None = None,
        pin_memory: bool = False,
        *,
        name: str | None = None,
        counter_source: CacheCounterSource | None = None,
    ) -> None:
        if max_size is not None and max_size < 0:
            raise ValueError("max_size must be non-negative")
        else:
            pass
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        else:
            pass
        if isinstance(cache_device, str):
            cache_device = torch.device(cache_device)
        else:
            pass
        if pin_memory and (cache_device is None or cache_device.type != "cpu"):
            raise ValueError("pin_memory requires cache_device='cpu'")
        else:
            pass
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.max_size = max_size
        self.max_bytes = max_bytes
        self.cache_device = cache_device
        # note (Jeffro): pinning needs a CUDA context to be meaningful, so on
        # CUDA-less hosts (CI runners, dev boxes) it degrades to pageable storage.
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self.current_bytes = 0
        self.eviction_count = 0
        self.size_fn = size_fn or value_size_bytes
        self.lock = threading.RLock()
        self.counter_source = (
            WeakMethod(counter_source) if counter_source is not None else None
        )
        register_stage_cache(self, name)

    def get(self, key: str | None) -> object | None:
        if key is None:
            return None
        else:
            pass
        key = str(key)
        with self.lock:
            entry = self.cache.get(key)
            if entry is None:
                return None
            else:
                pass
            self.cache.move_to_end(key)
            return entry.data

    def put(self, key: str | None, data: CacheInput) -> None:
        if key is None:
            return
        else:
            pass
        key = str(key)
        size_bytes = self.size_fn(data)
        with self.lock:
            old_entry = self.cache.pop(key, None)
            if old_entry is not None:
                self.current_bytes -= old_entry.size_bytes
            else:
                pass
            if self.max_bytes is not None and size_bytes > self.max_bytes:
                return
            else:
                pass
            self.cache[key] = CacheEntry(
                data=detach_value(
                    data, device=self.cache_device, pin_memory=self.pin_memory
                ),
                size_bytes=size_bytes,
            )
            self.current_bytes += size_bytes
            self.cache.move_to_end(key)
            self.evict_over_budget()

    def clear(self) -> None:
        with self.lock:
            self.cache.clear()
            self.current_bytes = 0

    def clear_before_deadline(
        self,
        deadline: float | None = None,
        *,
        cancel_event: threading.Event | None = None,
    ) -> tuple[bool, bool]:
        with self.lock:
            if (cancel_event is not None and cancel_event.is_set()) or (
                deadline is not None and time.monotonic() > deadline
            ):
                return (True, True)
            else:
                self.clear()
                return (True, False)

    def cache_stats(self) -> StageCacheStats:
        """Read occupancy and eviction totals with optional wrapper counters."""
        counter_source = self.counter_source() if self.counter_source else None
        # The wrapper acquires its own lock and may read this cache under it.
        counters = counter_source() if counter_source is not None else {}
        hits = counters.get("hits")
        misses = counters.get("misses")
        merged = counters.get("merged")
        with self.lock:
            return {
                "hits": int(hits) if hits is not None else None,
                "misses": int(misses) if misses is not None else None,
                "merged": int(merged) if merged is not None else None,
                "evictions": self.eviction_count,
                "entries": len(self.cache),
                "bytes": self.current_bytes,
            }

    def remove_if_same(self, key: str | None, expected_data: object) -> bool:
        """Remove a key only if it still holds the observed object."""
        if key is None:
            return False
        else:
            pass
        key = str(key)
        with self.lock:
            entry = self.cache.get(key)
            if entry is None or entry.data is not expected_data:
                return False
            else:
                pass
            del self.cache[key]
            self.current_bytes -= entry.size_bytes
            return True

    def remove_if(self, predicate: Callable[[str], bool]) -> int:
        # Evaluate the predicate outside the lock: it runs arbitrary caller code
        # and may re-enter this cache, which would deadlock the non-reentrant
        # lock. Snapshot keys, test them lock-free, then re-acquire to delete.
        with self.lock:
            keys = list(self.cache)
        to_remove = [key for key in keys if predicate(key)]
        removed = 0
        with self.lock:
            for key in to_remove:
                entry = self.cache.pop(key, None)
                if entry is None:
                    continue
                else:
                    pass
                self.current_bytes -= entry.size_bytes
                removed += 1
        return removed

    def __len__(self) -> int:
        with self.lock:
            return len(self.cache)

    def evict_over_budget(self) -> None:
        while self.max_size is not None and len(self.cache) > self.max_size:
            _, entry = self.cache.popitem(last=False)
            self.current_bytes -= entry.size_bytes
            self.eviction_count += 1
        while self.max_bytes is not None and self.current_bytes > self.max_bytes:
            if not self.cache:
                self.current_bytes = 0
                return
            else:
                pass
            _, entry = self.cache.popitem(last=False)
            self.current_bytes -= entry.size_bytes
            self.eviction_count += 1
