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


def create_shared_cache_app(
    stage_runner: SharedCacheStageRunner,
    tokenizer: object = None,
):
    """Create a lightweight FastAPI app exposing health, shared-cache, and OpenAI chat APIs.

    FastAPI is imported lazily so importing this module never requires it unless
    serving HTTP endpoints.
    """
    from fastapi import FastAPI, HTTPException, Request
    from pydantic import BaseModel, ValidationError

    from sglang_omni.proto.request import OmniRequest

    class AgentSpec(BaseModel):
        agent_id: str = "default"
        prompt_ids: List[int]
        view_order: Optional[List[str]] = None
        max_new_tokens: int = 16
        temperature: float = 0.0
        forbid_ids: List[int] = []

    class SharedCacheRunRequest(BaseModel):
        session_id: str = "default"
        shared_prefix_ids: Optional[List[int]] = None
        agents: List[AgentSpec]
        close_session: bool = True

    class ChatMessage(BaseModel):
        role: str
        content: str

    class ChatCompletionRequest(BaseModel):
        model: str = "shared-cache"
        messages: List[ChatMessage]
        max_tokens: int = 32
        temperature: float = 0.0

    app = FastAPI(title="sglang-omni SharedCache Async Agent API")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    async def run_shared_cache(http_req):
        try:
            req = SharedCacheRunRequest.model_validate(await http_req.json())
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        if not req.agents:
            raise HTTPException(status_code=400, detail="agents list must be non-empty")
        payloads = [
            StagePayload(
                request_id=f"{req.session_id}:{a.agent_id}",
                request=OmniRequest(inputs={}),
                data={
                    "session_id": req.session_id,
                    "agent_id": a.agent_id,
                    "shared_prefix_ids": req.shared_prefix_ids,
                    "prompt_ids": a.prompt_ids,
                    "view_order": a.view_order,
                    "max_new_tokens": a.max_new_tokens,
                    "temperature": a.temperature,
                    "forbid_ids": a.forbid_ids,
                },
            )
            for a in req.agents
        ]
        results = await stage_runner.handle_concurrent(payloads)
        if req.close_session:
            await stage_runner.close_session(req.session_id)
        return {
            "session_id": req.session_id,
            "outputs": [
                {
                    "agent_id": r.data.get("agent_id"),
                    "output_ids": r.data.get("output_ids", []),
                    "text": (
                        tokenizer.decode(r.data.get("output_ids", []))
                        if tokenizer is not None
                        else None
                    ),
                }
                for r in results
            ],
        }

    run_shared_cache.__annotations__ = {"http_req": Request}
    app.post("/v1/shared_cache/run")(run_shared_cache)

    async def chat_completions(http_req):
        if tokenizer is None:
            raise HTTPException(
                status_code=501,
                detail="tokenizer is required for /v1/chat/completions",
            )
        try:
            req = ChatCompletionRequest.model_validate(await http_req.json())
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        prompt_text = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        session_id = f"chat-{id(req)}"
        payload = StagePayload(
            request_id=session_id,
            request=OmniRequest(inputs={}),
            data={
                "session_id": session_id,
                "agent_id": "assistant",
                "prompt_ids": prompt_ids,
                "max_new_tokens": req.max_tokens,
                "temperature": req.temperature,
            },
        )
        result = await stage_runner.handle_payload(payload)
        await stage_runner.close_session(session_id)
        out_ids = result.data.get("output_ids", [])
        text = tokenizer.decode(out_ids)
        return {
            "id": session_id,
            "object": "chat.completion",
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "length" if len(out_ids) >= req.max_tokens else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(out_ids),
                "total_tokens": len(prompt_ids) + len(out_ids),
            },
        }

    chat_completions.__annotations__ = {"http_req": Request}
    app.post("/v1/chat/completions")(chat_completions)

    return app
