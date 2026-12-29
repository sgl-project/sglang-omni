# SPDX-License-Identifier: Apache-2.0
"""Lightweight asyncio frontend over ``SharedCacheScheduler``.

Equivalent of ``async_llm.llm.async_llm.AsyncLLM``: lets multiple agent
coroutines drive shared-cache prefill/decode concurrently on a single event
loop and batches them into the same ``SharedCacheScheduler.tick()`` step.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Optional, Sequence, Union

import torch

from sglang_omni.scheduling.shared_cache_scheduler import (
    SharedCacheBlock,
    SharedCacheContext,
    SharedCacheSamplingParams,
    SharedCacheScheduler,
    SharedCacheView,
)

TokenIds = Union[torch.Tensor, Sequence[int]]


@dataclass
class SharedCacheOutput:
    logits: Optional[torch.Tensor]
    block: SharedCacheBlock


class SharedCacheAsyncLLM:
    """Asyncio driver around ``SharedCacheScheduler``."""

    def __init__(self, scheduler: SharedCacheScheduler) -> None:
        self.scheduler = scheduler
        self._loop_task: Optional[asyncio.Task[None]] = None
        self._work_event: Optional[asyncio.Event] = None
        self._closed = False

    def _ensure_loop(self) -> None:
        if self._closed:
            raise RuntimeError("SharedCacheAsyncLLM is closed")
        loop = asyncio.get_running_loop()
        self.scheduler.future_factory = loop.create_future
        if self._work_event is None:
            self._work_event = asyncio.Event()
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = loop.create_task(self._tick_loop())

    async def _tick_loop(self) -> None:
        assert self._work_event is not None
        while not self._closed:
            if not self.scheduler.has_work:
                self._work_event.clear()
                if not self.scheduler.has_work:
                    await self._work_event.wait()
            # Yield once so concurrent coroutines woken by the previous tick
            # can enqueue their next step before we form the batch.
            await asyncio.sleep(0)
            while self.scheduler.has_work and not self._closed:
                self.scheduler.tick()
                await asyncio.sleep(0)

    async def create_block(self) -> SharedCacheBlock:
        return self.scheduler.create_block()

    async def free_block(self, block: SharedCacheBlock) -> None:
        self.scheduler.free_block(block)

    async def merge_blocks(
        self, left: SharedCacheBlock, right: SharedCacheBlock
    ) -> SharedCacheBlock:
        return self.scheduler.merge_blocks(left, right)

    async def prefill_block(
        self,
        input_ids: TokenIds,
        *,
        cache_view: Optional[Union[SharedCacheView, Sequence[SharedCacheBlock]]] = None,
        write_to: Optional[SharedCacheBlock] = None,
        return_logits: bool = False,
    ) -> SharedCacheOutput:
        self._ensure_loop()
        block = write_to if write_to is not None else self.scheduler.create_block()
        fut = self.scheduler.submit_prefill(
            input_ids,
            write_to=block,
            cache_view=cache_view,
            return_logits=return_logits,
        )
        assert self._work_event is not None
        self._work_event.set()
        logits = await fut
        return SharedCacheOutput(logits=logits, block=block)

    async def decode_step(
        self,
        context: SharedCacheContext,
        input_id: Optional[int] = None,
        *,
        forbid_ids: Sequence[int] = (),
        sampling_params: Optional[SharedCacheSamplingParams] = None,
        return_logits: bool = False,
    ):
        self._ensure_loop()
        if input_id is None:
            if context.next_input_id is None:
                raise ValueError("decode_step requires input_id or context.next_input_id")
            input_id = context.next_input_id
        fut = self.scheduler.submit_decode(
            context,
            input_id,
            forbid_ids=forbid_ids,
            sampling_params=sampling_params,
            return_logits=return_logits,
        )
        assert self._work_event is not None
        self._work_event.set()
        result = await fut
        tok = result[0] if return_logits else result
        context.next_input_id = tok
        return result

    async def async_generate(
        self,
        context: SharedCacheContext,
        *,
        first_token_id: Optional[int] = None,
        max_new_tokens: int = 32,
        stop_token_ids: Sequence[int] = (),
        forbid_ids: Sequence[int] = (),
        sampling_params: Optional[SharedCacheSamplingParams] = None,
    ) -> AsyncIterator[int]:
        if first_token_id is not None:
            context.next_input_id = int(first_token_id)
        stops = set(int(x) for x in stop_token_ids)
        for _ in range(max_new_tokens):
            tok = await self.decode_step(
                context,
                forbid_ids=forbid_ids,
                sampling_params=sampling_params,
            )
            yield tok
            if tok in stops:
                break

    async def close(self) -> None:
        self._closed = True
        if self._work_event is not None:
            self._work_event.set()
        if self._loop_task is not None:
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
