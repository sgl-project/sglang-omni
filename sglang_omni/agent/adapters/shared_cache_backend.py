# SPDX-License-Identifier: Apache-2.0
"""AgentBackend backed by PR #7085 SharedCacheAsyncLLM on NPU or CUDA.

Imported only on an accelerator host; core agent modules never import torch.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol
from uuid import uuid4

import torch

from sglang_omni.agent.backend import AgentBackend, AgentStreamSink
from sglang_omni.agent.tool_parser import (
    IncrementalToolCallParser,
    TextSegment,
    ToolCallSegment,
)
from sglang_omni.scheduling.shared_cache_async_frontend import SharedCacheAsyncLLM
from sglang_omni.scheduling.shared_cache_scheduler import (
    SharedCacheBlock,
    SharedCacheContext,
    SharedCacheSamplingParams,
    SharedCacheView,
)

logger = logging.getLogger(__name__)


class TextTokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> Sequence[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...


class SharedCacheAgentBackend(AgentBackend):
    """Forks views from immutable root chains and writes into private branch tails."""

    def __init__(
        self,
        llm: SharedCacheAsyncLLM,
        tokenizer: TextTokenizer,
        max_new_tokens: int = 1024,
        temperature: float = 0.6,
        stop_token_ids: Sequence[int] = (),
    ) -> None:
        self.llm = llm
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.sampling_params = SharedCacheSamplingParams(temperature=temperature)
        self.stop_token_ids = tuple(stop_token_ids)
        self.view_blocks: dict[str, list[SharedCacheBlock]] = {}
        self.tombstoned_views: dict[str, int] = {}
        self.session_view_ids: dict[str, set[str]] = {}
        self.allocated_blocks: dict[str, dict[int, SharedCacheBlock]] = {}

    def track_block(self, block: SharedCacheBlock, session_id: str) -> None:
        self.allocated_blocks.setdefault(session_id, {})[id(block)] = block

    async def create_session(self, session_id: str) -> None:
        self.session_view_ids.setdefault(session_id, set())
        self.allocated_blocks.setdefault(session_id, {})

    def register_view_session(self, view_id: str, session_id: str) -> None:
        self.session_view_ids.setdefault(session_id, set()).add(view_id)
        self.allocated_blocks.setdefault(session_id, {})

    def session_for_view(self, view_id: str) -> str:
        if ":root" in view_id:
            return view_id.split(":root", maxsplit=1)[0]
        elif ":branch:" in view_id:
            return view_id.split(":branch:", maxsplit=1)[0]
        else:
            return ""

    async def create_view(self, view_id: str, parent_view_id: str | None) -> None:
        session_id = self.session_for_view(view_id)
        if parent_view_id is not None and parent_view_id in self.view_blocks:
            if parent_view_id in self.tombstoned_views:
                raise ValueError(f"Cannot fork from tombstoned view {parent_view_id}")
            else:
                pass
            prefix = list(self.view_blocks[parent_view_id])
        else:
            prefix = []
        out_block = await self.llm.create_block()
        self.view_blocks[view_id] = [*prefix, out_block]
        if session_id:
            self.register_view_session(view_id, session_id)
            self.track_block(out_block, session_id)
        else:
            pass

    async def append_observation(
        self, view_id: str, observation_id: str, frame_id: str, text: str
    ) -> None:
        ids = [
            int(token_id)
            for token_id in self.tokenizer.encode(text, add_special_tokens=False)
        ]
        if not ids:
            return
        else:
            pass
        prior_blocks = self.view_blocks[view_id]
        obs_block = await self.llm.create_block()
        await self.llm.prefill_block(
            ids,
            cache_view=SharedCacheView(prior_blocks),
            write_to=obs_block,
            return_logits=False,
        )
        self.view_blocks[view_id].append(obs_block)
        session_id = self.session_for_view(view_id)
        if session_id:
            self.track_block(obs_block, session_id)
        else:
            pass

    async def generate(
        self, view_id: str, input_text: str, epoch: int, sink: AgentStreamSink
    ) -> None:
        if view_id in self.tombstoned_views:
            logger.debug(f"Skipping generate on tombstoned view {view_id}")
            return
        else:
            pass
        ids = [
            int(token_id)
            for token_id in self.tokenizer.encode(input_text, add_special_tokens=False)
        ]
        if not ids:
            raise ValueError(
                "SharedCacheAgentBackend.generate requires non-empty input_text"
            )
        else:
            pass

        blocks = self.view_blocks[view_id]
        out_block = blocks[-1]
        if len(ids) > 1:
            await self.llm.prefill_block(
                ids[:-1],
                cache_view=SharedCacheView(blocks[:-1]),
                write_to=out_block,
                return_logits=False,
            )
        else:
            pass

        ctx = SharedCacheContext(
            cache_view=SharedCacheView(blocks),
            output_block=out_block,
            next_input_id=ids[-1],
        )
        parser = IncrementalToolCallParser()
        async for token_id in self.llm.async_generate(
            ctx,
            first_token_id=ids[-1],
            max_new_tokens=self.max_new_tokens,
            stop_token_ids=self.stop_token_ids,
            sampling_params=self.sampling_params,
        ):
            piece = self.tokenizer.decode([int(token_id)])
            for segment in parser.feed(piece):
                if isinstance(segment, TextSegment):
                    await sink.emit_text(segment.text, epoch)
                elif isinstance(segment, ToolCallSegment):
                    await sink.emit_action(
                        segment.name,
                        segment.arguments_json,
                        f"act_{uuid4().hex}",
                        f"call_{uuid4().hex}",
                        epoch,
                    )
                else:
                    pass
        for segment in parser.finish():
            if isinstance(segment, TextSegment):
                await sink.emit_text(segment.text, epoch)
            else:
                pass
        if parser.invalid_drafts:
            logger.info(
                f"Discarded {len(parser.invalid_drafts)} incomplete tool drafts on {view_id}"
            )
        else:
            pass

    async def probe(
        self, view_id: str, prompt_text: str, candidates: Sequence[str]
    ) -> dict[str, float]:
        if not candidates:
            return {}
        else:
            pass
        prompt_ids = [
            int(token_id)
            for token_id in self.tokenizer.encode(prompt_text, add_special_tokens=False)
        ]
        if not prompt_ids:
            raise ValueError("probe prompt_text must encode to at least one token")
        else:
            pass

        prior_blocks = self.view_blocks[view_id]
        scratch = await self.llm.create_block()
        try:
            output = await self.llm.prefill_block(
                prompt_ids,
                cache_view=SharedCacheView(prior_blocks),
                write_to=scratch,
                return_logits=True,
            )
            if output.logits is None:
                raise RuntimeError("prefill_block returned no logits for probe")
            else:
                pass
            logits = output.logits.reshape(-1)
            candidate_token_ids = []
            for candidate in candidates:
                encoded = self.tokenizer.encode(candidate, add_special_tokens=False)
                if not encoded:
                    raise ValueError(f"Candidate {candidate} encodes to zero tokens")
                else:
                    candidate_token_ids.append(int(encoded[0]))
            index_tensor = torch.tensor(
                candidate_token_ids, dtype=torch.long, device=logits.device
            )
            probabilities = torch.softmax(logits[index_tensor].float(), dim=0).tolist()
            return {
                candidate: float(probability)
                for candidate, probability in zip(
                    candidates, probabilities, strict=True
                )
            }
        finally:
            await self.llm.free_block(scratch)

    async def cancel_stream(self, stream_id: str, epoch: int) -> None:
        # Running decode loops stop via asyncio task cancellation from the coordinator.
        return None

    async def tombstone_view(self, view_id: str, epoch: int) -> None:
        self.tombstoned_views[view_id] = epoch
        self.view_blocks.pop(view_id, None)

    async def flush_committed_block(self, view_id: str, state_version: int) -> None:
        """Commit finalized branch blocks into the session root chain by reference."""

        if view_id in self.tombstoned_views or ":branch:" not in view_id:
            return
        else:
            pass
        session_id, _ = view_id.split(":branch:", maxsplit=1)
        root_view = f"{session_id}:root"
        if root_view not in self.view_blocks or view_id not in self.view_blocks:
            return
        else:
            pass
        root_blocks = self.view_blocks[root_view]
        root_tail = root_blocks[-1]
        branch_tail = self.view_blocks[view_id][-1]
        if branch_tail.num_tokens == 0:
            return
        else:
            pass
        # Non-destructive merge keeps root_tail valid for other live branch views.
        combined = await self.llm.merge_blocks(root_tail, branch_tail)
        self.view_blocks[root_view][-1] = combined
        self.track_block(combined, session_id)

    async def close_session(self, session_id: str) -> None:
        views = self.session_view_ids.pop(session_id, set())
        blocks = self.allocated_blocks.pop(session_id, {})
        for view_id in views:
            self.view_blocks.pop(view_id, None)
            self.tombstoned_views.pop(view_id, None)
        for block in blocks.values():
            await self.llm.free_block(block)
