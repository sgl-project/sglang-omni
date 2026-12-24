# SPDX-License-Identifier: Apache-2.0
"""Cache administration and per-repeat counter differences for benchmarks."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Literal

import requests
from pydantic import BaseModel, BeforeValidator, Field, StrictBool

from benchmarks.benchmarker.results import (
    CacheDelta,
    CacheKey,
    CacheLocation,
    PrefixCacheDelta,
)
from benchmarks.benchmarker.runner import dispatch_observer
from sglang_omni.http.admin_auth import admin_auth_headers

logger = logging.getLogger(__name__)

# Allow the server's 60-second admin deadline to return partial receipts.
CACHE_ADMIN_TIMEOUT_S = 65
FLUSH_BUSY_RETRY_DELAYS_S = (0.2, 0.5, 1.0)


def valid_counter(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


RemoteCounter = Annotated[int | None, BeforeValidator(valid_counter)]
CacheAction = Literal["flush_cache", "cache_stats"]


class CacheCounters(BaseModel):
    hits: RemoteCounter = None
    misses: RemoteCounter = None
    merged: RemoteCounter = None
    evictions: RemoteCounter = None


class PrefixCounters(BaseModel):
    new_tokens: RemoteCounter = None
    cached_tokens: RemoteCounter = None


@dataclass
class CacheSnapshot:
    """Lifetime counters at the start or end of a timed pass."""

    caches: dict[CacheKey, CacheCounters] = field(default_factory=dict)
    prefixes: dict[CacheLocation, PrefixCounters] = field(default_factory=dict)


class CacheData(BaseModel):
    prefix_cache: PrefixCounters | str | None = None
    rank_results: list[CacheReceipt] | None = None
    stage_caches: dict[str, CacheCounters] = Field(default_factory=dict)
    process_caches: dict[str, CacheCounters] = Field(default_factory=dict)


class CacheReceipt(BaseModel):
    stage: str
    rank: int | None = None
    role: str | None = None
    success: StrictBool
    data: CacheData


class CacheResponse(BaseModel):
    action: CacheAction
    success: StrictBool
    results: list[CacheReceipt]


def cache_request(base_url: str, action: CacheAction) -> CacheResponse:
    """Send a cache admin request and validate the stage and rank receipts."""
    with requests.Session() as session:
        session.trust_env = False
        response = session.request(
            "POST" if action == "flush_cache" else "GET",
            f"{base_url.rstrip('/')}/{action}",
            headers=admin_auth_headers(),
            timeout=CACHE_ADMIN_TIMEOUT_S,
            allow_redirects=False,
        )
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError(f"Unexpected HTTP {response.status_code} from /{action}")
        else:
            result = CacheResponse.model_validate_json(response.content)
    if result.action != action or (
        result.success
        and any(
            not item.success
            or any(not rank.success for rank in item.data.rank_results or [])
            for item in result.results
        )
    ):
        raise ValueError(f"Inconsistent /{action} response")
    else:
        return result


def try_flush_cache(base_url: str) -> str | None:
    """Return None on success or a reason to restart the managed server.

    Raise RuntimeError on authentication or protocol errors.
    """
    for attempt in range(len(FLUSH_BUSY_RETRY_DELAYS_S) + 1):
        try:
            result = cache_request(base_url, "flush_cache")
        except requests.HTTPError as error:
            status = error.response.status_code
            if status in (401, 403):
                raise RuntimeError(
                    f"/flush_cache HTTP {status}: check SGLANG_OMNI_ADMIN_KEY"
                ) from None
            elif status == 400:
                refused = False
                try:
                    detail = error.response.json()["detail"]
                    refused = (
                        isinstance(detail, dict) and detail.get("success") is False
                    )
                except (ValueError, KeyError, TypeError):
                    pass
                if refused:
                    if attempt < len(FLUSH_BUSY_RETRY_DELAYS_S):
                        time.sleep(FLUSH_BUSY_RETRY_DELAYS_S[attempt])
                        continue
                    else:
                        return "server refused /flush_cache"
                else:
                    pass
            elif status in (404, 405) or status >= 500:
                return f"/flush_cache HTTP {status}"
            else:
                pass
            raise RuntimeError(f"Unexpected /flush_cache HTTP {status}") from None
        except (requests.Timeout, requests.ConnectionError) as error:
            return f"/flush_cache {type(error).__name__}"
        except ValueError:
            raise RuntimeError("Invalid /flush_cache response") from None
        if result.success:
            return None
        elif attempt < len(FLUSH_BUSY_RETRY_DELAYS_S):
            time.sleep(FLUSH_BUSY_RETRY_DELAYS_S[attempt])
            continue
        else:
            return "server refused /flush_cache"
    return "server refused /flush_cache"


def cache_snapshot(base_url: str) -> CacheSnapshot | None:
    """Read lifetime counters across stages and ranks, or return None if unavailable."""
    try:
        result = cache_request(base_url, "cache_stats")
    except requests.HTTPError as error:
        logger.warning(f"/cache_stats unavailable: HTTP {error.response.status_code}")
        return None
    except (requests.RequestException, ValueError) as error:
        logger.warning(f"/cache_stats unavailable: {type(error).__name__}")
        return None
    if not result.success:
        logger.warning("Server refused /cache_stats")
        return None
    else:
        snapshot = CacheSnapshot()
        for stage in result.results:
            # note (Jiayu Liu): The TP stage repeats the leader's counters, which rank_results already includes.
            for item in stage.data.rank_results or [stage]:
                location = CacheLocation(
                    stage=item.stage, rank=item.rank, role=item.role
                )
                if isinstance(item.data.prefix_cache, PrefixCounters):
                    snapshot.prefixes[location] = item.data.prefix_cache
                else:
                    pass
                for scope, caches in (
                    ("stage_caches", item.data.stage_caches),
                    ("process_caches", item.data.process_caches),
                ):
                    for cache_id, counters in caches.items():
                        key = CacheKey(
                            **location.model_dump(), scope=scope, cache_id=cache_id
                        )
                        snapshot.caches[key] = counters
        return snapshot


def difference(start: int | None, end: int | None) -> int | None:
    """Missing or reset counters are distinct from a measured zero."""
    return (
        end - start if start is not None and end is not None and start <= end else None
    )


def cache_delta(
    before: CacheSnapshot | None, after: CacheSnapshot | None
) -> tuple[list[CacheDelta] | None, list[PrefixCacheDelta] | None]:
    """Return cache counter deltas and prefix token statistics for one timed pass."""
    if before is None or after is None:
        return None, None
    else:
        pass

    rows = []
    unknown = CacheCounters()
    for key in dict.fromkeys((*before.caches, *after.caches)):
        start = before.caches.get(key, unknown)
        end = after.caches.get(key, unknown)
        rows.append(
            CacheDelta(
                **key.model_dump(),
                hits=difference(start.hits, end.hits),
                misses=difference(start.misses, end.misses),
                merged=difference(start.merged, end.merged),
                evictions=difference(start.evictions, end.evictions),
            )
        )

    prefixes = []
    unknown_prefix = PrefixCounters()
    for location in dict.fromkeys((*before.prefixes, *after.prefixes)):
        first = before.prefixes.get(location, unknown_prefix)
        last = after.prefixes.get(location, unknown_prefix)
        new_tokens = difference(first.new_tokens, last.new_tokens)
        cached_tokens = difference(first.cached_tokens, last.cached_tokens)
        if new_tokens is not None and cached_tokens is not None:
            # note (Jiayu Liu): The server's lifetime cached share includes tokens from earlier passes.
            total_tokens = new_tokens + cached_tokens
            share = cached_tokens / total_tokens if total_tokens else None
        else:
            share = None
        prefixes.append(
            PrefixCacheDelta(
                **location.model_dump(),
                new_tokens=new_tokens,
                cached_tokens=cached_tokens,
                cached_share=share,
            )
        )
    return rows or None, prefixes or None


@asynccontextmanager
async def observe_repeat_cache(
    base_url: str, *, enabled: bool = True
) -> AsyncIterator[list[CacheSnapshot | None]]:
    """Capture before/after /cache_stats snapshots around BenchmarkRunner dispatch."""
    snapshots: list[CacheSnapshot | None] = []

    async def observe() -> None:
        snapshots.append(await asyncio.to_thread(cache_snapshot, base_url))

    token = dispatch_observer.set(observe if enabled else None)
    try:
        yield snapshots
    finally:
        dispatch_observer.reset(token)
