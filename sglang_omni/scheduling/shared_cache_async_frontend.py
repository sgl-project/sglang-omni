# SPDX-License-Identifier: Apache-2.0
"""Lightweight asyncio frontend over ``SharedCacheScheduler``.

Equivalent of ``async_llm.llm.async_llm.AsyncLLM``: lets multiple agent
coroutines drive shared-cache prefill/decode concurrently on a single event
loop and batches them into the same ``SharedCacheScheduler.tick()`` step.

Supports:
- Unified ``forward()`` / ``__call__()`` routing (plain prefill, conditional
  prefill, single-token decode)
- Standalone ``sample(logits_or_output, **overrides)`` with optional
  ``GenerationConfig`` defaults
- Optional ``model_path`` auto-loading for ``tokenizer`` / ``processor`` /
  ``generation_config``
- ``append_block(left, right)`` (including self-duplication) and ``merge_blocks``
- Multimodal prefill kwargs (``pixel_values``, ``image_grid_thw``,
  ``mm_token_type_ids``, ``mrope_rel``, ``input_embeds``)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional, Sequence, Union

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

    def __init__(
        self,
        scheduler: SharedCacheScheduler,
        *,
        model_path: Optional[str] = None,
        tokenizer: Any = None,
        processor: Any = None,
        generation_config: Any = None,
    ) -> None:
        self.scheduler = scheduler
        self.model_path = model_path
        self.tokenizer = tokenizer
        self.processor = processor
        self.generation_config = generation_config
        if model_path is not None:
            if self.tokenizer is None:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_path, trust_remote_code=True
                )
            if self.generation_config is None:
                try:
                    from transformers import GenerationConfig

                    self.generation_config = GenerationConfig.from_pretrained(model_path)
                except OSError:
                    self.generation_config = None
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

    async def append_block(
        self, left: SharedCacheBlock, right: SharedCacheBlock
    ) -> SharedCacheBlock:
        return self.scheduler.append_block(left, right)

    async def prefill_block(
        self,
        input_ids: TokenIds,
        *,
        cache_view: Optional[Union[SharedCacheView, Sequence[SharedCacheBlock]]] = None,
        write_to: Optional[SharedCacheBlock] = None,
        return_logits: bool = False,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        mrope_rel: Optional[torch.Tensor] = None,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> SharedCacheOutput:
        self._ensure_loop()
        block = write_to if write_to is not None else self.scheduler.create_block()
        fut = self.scheduler.submit_prefill(
            input_ids,
            write_to=block,
            cache_view=cache_view,
            return_logits=return_logits,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            mrope_rel=mrope_rel,
            input_embeds=input_embeds,
        )
        assert self._work_event is not None
        self._work_event.set()
        logits = await fut
        return SharedCacheOutput(logits=logits, block=block)

    async def __call__(self, *args: Any, **kwargs: Any) -> SharedCacheOutput:
        return await self.forward(*args, **kwargs)

    async def forward(
        self,
        input_ids: Optional[TokenIds] = None,
        cache_view: Union[SharedCacheContext, SharedCacheView, Sequence[SharedCacheBlock], None] = None,
        *,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        mrope_rel: Optional[torch.Tensor] = None,
        input_embeds: Optional[torch.Tensor] = None,
        write_to: Optional[SharedCacheBlock] = None,
        return_logits: bool = True,
    ) -> SharedCacheOutput:
        """Unified async forward routing to prefill, conditional prefill, or decode."""
        # Case 1: no input_ids -> decode one step from SharedCacheContext.next_input_id
        if input_ids is None:
            if not isinstance(cache_view, SharedCacheContext):
                raise ValueError(
                    "forward(input_ids=None) requires cache_view to be a SharedCacheContext"
                )
            res = await self.decode_step(
                cache_view,
                return_logits=return_logits,
            )
            logits = res[1] if return_logits else None
            return SharedCacheOutput(logits=logits, block=cache_view.output_block)

        ids_t = torch.as_tensor(input_ids).flatten()
        # Case 2: single text token with a SharedCacheContext -> decode step
        if (
            ids_t.numel() == 1
            and isinstance(cache_view, SharedCacheContext)
            and pixel_values is None
            and input_embeds is None
        ):
            res = await self.decode_step(
                cache_view,
                input_id=int(ids_t.item()),
                return_logits=return_logits,
            )
            logits = res[1] if return_logits else None
            return SharedCacheOutput(logits=logits, block=cache_view.output_block)

        # Case 3: plain prefill or conditional prefill
        ctx_view: Optional[Union[SharedCacheView, Sequence[SharedCacheBlock]]]
        target_block = write_to
        if isinstance(cache_view, SharedCacheContext):
            ctx_view = cache_view.cache_view
            if target_block is None:
                target_block = cache_view.output_block
        else:
            ctx_view = cache_view
        return await self.prefill_block(
            ids_t,
            cache_view=ctx_view,
            write_to=target_block,
            return_logits=return_logits,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            mrope_rel=mrope_rel,
            input_embeds=input_embeds,
        )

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

    async def sample(
        self,
        logits: Union[torch.Tensor, SharedCacheOutput],
        *,
        forbid_ids: Sequence[int] = (),
        history_token_ids: Sequence[int] = (),
        **param_overrides: Any,
    ) -> int:
        """Sample a token from raw logits (or ``SharedCacheOutput``)."""
        if isinstance(logits, SharedCacheOutput):
            if logits.logits is None:
                raise ValueError("SharedCacheOutput.logits is None; call forward with return_logits=True")
            tensor = logits.logits
        else:
            tensor = logits

        defaults: dict[str, Any] = {}
        gc = self.generation_config
        if gc is not None:
            if getattr(gc, "do_sample", False):
                if getattr(gc, "temperature", None) is not None:
                    defaults["temperature"] = float(gc.temperature)
                if getattr(gc, "top_p", None) is not None:
                    defaults["top_p"] = float(gc.top_p)
                if getattr(gc, "top_k", None) is not None:
                    defaults["top_k"] = int(gc.top_k)
            if getattr(gc, "repetition_penalty", None) is not None:
                defaults["repetition_penalty"] = float(gc.repetition_penalty)
        defaults.update(param_overrides)
        params = SharedCacheSamplingParams(**defaults)
        return self.scheduler.sample_logits(
            tensor,
            params,
            forbid_ids=forbid_ids,
            history_token_ids=history_token_ids,
        )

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
