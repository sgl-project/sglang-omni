# SPDX-License-Identifier: Apache-2.0
"""BenchmarkRunner: warmup + concurrent dispatch with semaphore and rate limiting."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import itertools
import logging
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Coroutine, Protocol

import aiohttp
import numpy as np
from tqdm.asyncio import tqdm

from benchmarks.benchmarker.data import RequestClass, RequestResult
from benchmarks.dataset.seedtts import SampleInput

logger = logging.getLogger(__name__)

SendFn = Callable[[aiohttp.ClientSession, Any], Coroutine[Any, Any, RequestResult]]
REQUEST_ID_TAGS: dict[RequestClass, str] = {"non_streaming": "n", "streaming": "s"}


class AfterSendFn(Protocol):
    async def __call__(self, result: RequestResult) -> None: ...


def resolve_warmup(warmup: int | None, max_concurrency: int) -> int:
    # note (luojiaxuan): warmup=None means match the configured concurrency, so
    # the timed cohort is not the first to absorb concurrency-shaped cold work.
    # An explicit count always wins, including 0 to disable warmup entirely.
    if warmup is not None:
        return warmup
    return max_concurrency if max_concurrency > 0 else 1


@dataclass
class RunConfig:
    max_concurrency: int = 1
    request_rate: float = float("inf")
    warmup: int | None = None
    disable_tqdm: bool = False
    timeout_s: int = 300
    # note (luojiaxuan): seeds the Poisson inter-arrival draws so every run
    # offers the same arrival sequence; None draws a fresh sequence per run.
    arrival_seed: int | None = None
    trust_env: bool = False

    @property
    def effective_warmup(self) -> int:
        return resolve_warmup(self.warmup, self.max_concurrency)


class BenchmarkRunner:
    """Support concurrent requests sending in a single benchmark run.

    Note (chenyang):
    max_concurrency is default to 1, thus all the requests are runs sequentially.

    TODO (chenyang):
    Current concurrency implementation of models are not fully supported.
    https://github.com/sgl-project/sglang-omni/issues/229
    https://github.com/sgl-project/sglang-omni/issues/228
    """

    def __init__(self, config: RunConfig) -> None:
        self.config = config
        self.wall_clock_s: float = 0.0

    async def run(
        self,
        samples: list,
        send_fn: SendFn,
        *,
        after_send: AfterSendFn | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> list[RequestResult]:
        """Run warmup and a timed dispatch pass; a caller-provided session owns its timeout and trust_env settings."""
        async with contextlib.AsyncExitStack() as stack:
            if session is None:
                timeout = aiohttp.ClientTimeout(total=self.config.timeout_s)
                # note (Zhang Yiyang): The semaphore bounds concurrency; the HTTP pool must not impose another cap.
                connector = aiohttp.TCPConnector(limit=0)
                active_session = await stack.enter_async_context(
                    aiohttp.ClientSession(
                        timeout=timeout,
                        connector=connector,
                        trust_env=self.config.trust_env,
                    )
                )
            else:
                active_session = session

            if self.config.effective_warmup > 0:
                await self._warmup(active_session, samples, send_fn)
            else:
                pass

            logger.info(
                "Benchmarking %d requests (max_concurrency=%s)...",
                len(samples),
                self.config.max_concurrency,
            )
            # note (evanderfff123-boop): collect prior-pass garbage and pause cyclic GC across the timed pass so a client Gen-2 sweep cannot freeze the opening burst.
            gc.collect()
            gc_was_enabled = gc.isenabled()
            gc.disable()
            t0 = time.perf_counter()
            try:
                results, follow_up_tasks = await self._dispatch(
                    active_session, samples, send_fn, after_send
                )
                self.wall_clock_s = time.perf_counter() - t0
            finally:
                if gc_was_enabled:
                    gc.enable()
                else:
                    pass
            # note (Yucheng Hu): only the final collection drain is outside the timed window.
            try:
                await asyncio.gather(*follow_up_tasks)
            except BaseException:
                for task in follow_up_tasks:
                    task.cancel()
                await asyncio.gather(*follow_up_tasks, return_exceptions=True)
                raise
        return results

    async def _warmup(
        self,
        session: aiohttp.ClientSession,
        samples: list,
        send_fn: SendFn,
    ) -> None:
        count = self.config.effective_warmup if samples else 0
        logger.info("Warmup (%d requests)...", count)
        semaphore = (
            asyncio.Semaphore(self.config.max_concurrency)
            if self.config.max_concurrency
            else None
        )

        async def _limited(sample: Any) -> RequestResult:
            if semaphore is None:
                return await send_fn(session, sample)
            async with semaphore:
                return await send_fn(session, sample)

        # note (luojiaxuan): The measured cohort reuses this same sample list,
        # so warming distinct samples would pre-fill per-sample server caches,
        # such as the MOSS-TTS reference-audio cache, for requests that are
        # about to be timed. Repeat one sample to get the concurrency shape
        # without widening that bias as concurrency grows.
        tasks = [asyncio.create_task(_limited(samples[0])) for _ in range(count)]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        for i, result in enumerate(results):
            status = "ok" if result.is_success else result.error
            logger.info("  warmup %d/%d: %s", i + 1, count, status)
            if not result.is_success:
                raise ValueError(
                    "Warmup failed - Please make sure benchmark arguments are "
                    f"correctly specified. Error: {result.error}"
                )

    async def _dispatch(
        self,
        session: aiohttp.ClientSession,
        samples: list,
        send_fn: SendFn,
        after_send: AfterSendFn | None,
    ) -> tuple[list[RequestResult], list[asyncio.Task[None]]]:
        follow_up_tasks: list[asyncio.Task[None]] = []
        pbar = tqdm(total=len(samples), disable=self.config.disable_tqdm)
        open_loop = self.config.request_rate != float("inf")
        if not open_loop and self.config.max_concurrency > 0:
            # note (evanderfff123-boop): run one worker per slot instead of creating one task per sample up front so opening bursts start sending without allocating the whole pass first.
            slot_results: list[RequestResult | None] = [None] * len(samples)
            sample_iter = iter(enumerate(samples))
            worker_count = min(self.config.max_concurrency, len(samples))

            async def run_slot_worker() -> None:
                for index, sample in sample_iter:
                    result = await send_fn(session, sample)
                    result.waited_for_slot = index >= self.config.max_concurrency
                    slot_results[index] = result
                    if after_send is not None:
                        follow_up_tasks.append(asyncio.create_task(after_send(result)))
                    else:
                        pass
                    pbar.update(1)

            try:
                await asyncio.gather(*(run_slot_worker() for _ in range(worker_count)))
            finally:
                pbar.close()
            completed_results: list[RequestResult] = []
            for result in slot_results:
                assert result is not None
                completed_results.append(result)
            return completed_results, follow_up_tasks
        else:
            pass

        semaphore = (
            asyncio.Semaphore(self.config.max_concurrency)
            if self.config.max_concurrency
            else None
        )
        loop = asyncio.get_running_loop()
        # note (luojiaxuan): arrivals are planned as offsets from the dispatch
        # start and each request waits for its own offset, so one late send
        # does not push every later arrival back.
        planned_offsets = (
            np.cumsum(
                np.random.default_rng(self.config.arrival_seed).exponential(
                    1.0 / self.config.request_rate, len(samples)
                )
            )
            if open_loop
            else np.zeros(len(samples))
        )
        dispatch_start = loop.time()

        async def _limited(sample: Any, planned_at: float) -> RequestResult:
            if semaphore:
                waited_for_slot = semaphore.locked()
                async with semaphore:
                    sent_at = loop.time()
                    result = await send_fn(session, sample)
                result.waited_for_slot = waited_for_slot
            else:
                sent_at = loop.time()
                result = await send_fn(session, sample)
            if open_loop:
                result.dispatch_lateness_s = sent_at - planned_at
            if after_send is not None:
                follow_up_tasks.append(asyncio.create_task(after_send(result)))
            pbar.update(1)
            return result

        tasks: list[asyncio.Task[RequestResult]] = []
        completed_requests: asyncio.Queue[asyncio.Task[RequestResult] | None] = (
            asyncio.Queue()
        )

        async def schedule_arrivals() -> None:
            try:
                for sample, offset in zip(samples, planned_offsets):
                    planned_at = dispatch_start + float(offset)
                    if open_loop:
                        await asyncio.sleep(max(0.0, planned_at - loop.time()))
                    else:
                        pass
                    request_task = asyncio.create_task(_limited(sample, planned_at))
                    tasks.append(request_task)
                    request_task.add_done_callback(completed_requests.put_nowait)
            finally:
                completed_requests.put_nowait(None)

        arrival_task = asyncio.create_task(schedule_arrivals())
        try:
            while (completed_request := await completed_requests.get()) is not None:
                completed_request.result()
            await arrival_task
            results: list[RequestResult] = list(await asyncio.gather(*tasks))
        except BaseException:
            arrival_task.cancel()
            for task in tasks:
                task.cancel()
            await asyncio.gather(arrival_task, *tasks, return_exceptions=True)
            for task in follow_up_tasks:
                task.cancel()
            await asyncio.gather(*follow_up_tasks, return_exceptions=True)
            raise
        finally:
            pbar.close()
        return results, follow_up_tasks


@dataclass(frozen=True, kw_only=True)
class ClientGroup:
    """Closed loop clients of one request class that walk the pool from first_sample_index."""

    request_class: RequestClass
    clients: int
    send_fn: SendFn
    first_sample_index: int


@dataclass(kw_only=True)
class FixedDurationRun:
    results: list[RequestResult]
    issued_samples: list[SampleInput]


async def run_fixed_duration(
    groups: list[ClientGroup],
    samples: list[SampleInput],
    *,
    settle_s: float,
    duration_s: float,
    should_warm_up: bool,
    timeout_s: int,
    after_send: AfterSendFn | None,
) -> FixedDurationRun:
    """Run every group closed loop for settle_s plus duration_s, then drain."""
    if not samples:
        raise ValueError("a fixed duration run needs at least one sample")
    else:
        pass
    results: list[RequestResult] = []
    issued_samples: list[SampleInput] = []
    follow_up_tasks: list[asyncio.Task[None]] = []
    request_numbers = {group.request_class: itertools.count() for group in groups}
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        if should_warm_up:
            warmup_results = await asyncio.gather(
                *(
                    group.send_fn(session, samples[group.first_sample_index])
                    for group in groups
                    for _ in range(group.clients)
                )
            )
            errors = [
                result.error for result in warmup_results if not result.is_success
            ]
            logger.info(f"Warmup: {len(warmup_results)} requests, {len(errors)} failed")
            if errors:
                raise ValueError(
                    f"Warmup failed, check the benchmark arguments. Error: {errors[0]}"
                )
            else:
                pass
        else:
            pass
        gc.collect()
        window_start_s = time.perf_counter() + settle_s
        deadline_s = window_start_s + duration_s

        async def run_client(group: ClientGroup) -> None:
            is_failed = False
            while not is_failed and time.perf_counter() < deadline_s:
                request_number = next(request_numbers[group.request_class])
                pool_sample = samples[
                    (group.first_sample_index + request_number) % len(samples)
                ]
                tag = REQUEST_ID_TAGS[group.request_class]
                sample = replace(
                    pool_sample,
                    sample_id=f"{pool_sample.sample_id}#{tag}{request_number}",
                )
                issued_samples.append(sample)
                sent_at_s = time.perf_counter() - window_start_s
                result = await group.send_fn(session, sample)
                result.request_class = group.request_class
                result.sent_at_s = sent_at_s
                result.finished_at_s = time.perf_counter() - window_start_s
                results.append(result)
                if after_send is not None:
                    follow_up_tasks.append(asyncio.create_task(after_send(result)))
                else:
                    pass
                is_failed = not result.is_success

        logger.info(
            f"Running {sum(group.clients for group in groups)} closed loop clients "
            f"for {settle_s} s settle and a {duration_s} s window"
        )
        await asyncio.gather(
            *(run_client(group) for group in groups for _ in range(group.clients))
        )
        await asyncio.gather(*follow_up_tasks)
    return FixedDurationRun(results=results, issued_samples=issued_samples)
