# SPDX-License-Identifier: Apache-2.0
"""Lightweight sglang-omni pipeline stage adapter for SharedCacheScheduler.

Bridges ``sglang_omni.proto.request.StagePayload`` requests onto a shared-cache
multi-agent ``SharedCacheScheduler`` / ``SharedCacheAsyncLLM`` runtime so a
text-only shared-cache stage can plug directly into an ``sglang-omni`` pipeline.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.shared_cache_async_frontend import SharedCacheAsyncLLM
from sglang_omni.scheduling.shared_cache_scheduler import (
    SharedCacheBlock,
    SharedCacheContext,
    SharedCacheSamplingParams,
    SharedCacheScheduler,
)


@dataclass
class SharedCacheStageSession:
    """Tracks blocks owned by a single multi-agent session inside the stage."""

    session_id: str
    shared_blocks: Dict[str, SharedCacheBlock] = field(default_factory=dict)
    contexts: Dict[str, SharedCacheContext] = field(default_factory=dict)
    prompt_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SharedCacheStageRunner:
    """Single-stage adapter exposing ``handle_payload`` / ``close_session``.

    Expected ``StagePayload.data`` keys:
    - ``session_id`` (str): logical session grouping shared blocks.
    - ``agent_id`` (str): agent name within the session (default: ``"default"``).
    - ``prompt_ids`` (list[int]): token ids to prefill into this agent's block.
    - ``shared_prefix_ids`` (list[int], optional): shared prompt block prefilled once
      under key ``"prompt"``.
    - ``view_order`` (list[str], optional): ordered block names (e.g.
      ``["prompt", "reply", "think"]``).
    - ``max_new_tokens`` (int, optional): decode length (default: 16).
    - ``temperature`` (float, optional): sampling temperature (default: 0.0).
    - ``forbid_ids`` (list[int], optional): forbidden token ids during decode.
    """

    def __init__(self, scheduler: SharedCacheScheduler) -> None:
        self.scheduler = scheduler
        self.llm = SharedCacheAsyncLLM(scheduler)
        self.sessions: Dict[str, SharedCacheStageSession] = {}

    def _get_or_create_session(self, session_id: str) -> SharedCacheStageSession:
        sess = self.sessions.get(session_id)
        if sess is None:
            sess = SharedCacheStageSession(session_id=session_id)
            self.sessions[session_id] = sess
        return sess

    async def handle_payload(self, payload: StagePayload) -> StagePayload:
        data = dict(payload.data or {})
        session_id = str(data.get("session_id", payload.request_id))
        agent_id = str(data.get("agent_id", "default"))
        sess = self._get_or_create_session(session_id)

        # Prefill shared prompt block once per session if provided (guarded against races)
        shared_prefix_ids: Optional[Sequence[int]] = data.get("shared_prefix_ids")
        if shared_prefix_ids:
            async with sess.prompt_lock:
                if "prompt" not in sess.shared_blocks:
                    p_out = await self.llm.prefill_block(
                        shared_prefix_ids, return_logits=False
                    )
                    sess.shared_blocks["prompt"] = p_out.block

        # Prefill agent's own block if not yet created
        prompt_ids: Sequence[int] = data["prompt_ids"]
        ctx_blocks = []
        if "prompt" in sess.shared_blocks:
            ctx_blocks.append(sess.shared_blocks["prompt"])
        out = await self.llm.prefill_block(
            prompt_ids, cache_view=ctx_blocks, return_logits=True
        )
        sess.shared_blocks[agent_id] = out.block
        first_tok = int(out.logits.argmax().item()) if out.logits is not None else 0

        # Resolve view order across agents (supports arbitrary cross-agent visibility)
        view_order: Optional[Sequence[str]] = data.get("view_order")
        if view_order:
            view_blocks = [
                sess.shared_blocks[name]
                for name in view_order
                if name in sess.shared_blocks
            ]
        else:
            view_blocks = list(ctx_blocks) + [out.block]
        if out.block not in view_blocks:
            view_blocks.append(out.block)

        ctx = SharedCacheContext(cache_view=view_blocks, output_block=out.block)
        sess.contexts[agent_id] = ctx

        max_new_tokens = int(data.get("max_new_tokens", 16))
        sp = SharedCacheSamplingParams(temperature=float(data.get("temperature", 0.0)))
        forbid_ids: Sequence[int] = data.get("forbid_ids", ())

        output_ids: List[int] = [first_tok]
        if max_new_tokens > 1:
            async for tok in self.llm.async_generate(
                ctx,
                first_token_id=first_tok,
                max_new_tokens=max_new_tokens - 1,
                forbid_ids=forbid_ids,
                sampling_params=sp,
            ):
                output_ids.append(tok)

        data["output_ids"] = output_ids
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data=data,
        )

    async def handle_concurrent(
        self, payloads: Sequence[StagePayload]
    ) -> List[StagePayload]:
        """Run multiple agent payloads concurrently so their decode steps batch together."""
        return list(await asyncio.gather(*(self.handle_payload(p) for p in payloads)))

    async def close_session(self, session_id: str) -> None:
        sess = self.sessions.pop(session_id, None)
        if sess is None:
            return
        for blk in sess.shared_blocks.values():
            await self.llm.free_block(blk)

    async def close(self) -> None:
        for sid in list(self.sessions.keys()):
            await self.close_session(sid)
        await self.llm.close()
