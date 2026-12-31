# SPDX-License-Identifier: Apache-2.0
"""Qwen4-native SharedCache AgentBackend for Ascend NPU serving.

Uses the model checkpoint official encoding_qwen4.py Qwen4ChatEncoder and
parse_assistant_response_ids so system tool schemas, chat roles, thinking blocks,
and XML-style tool calls match Qwen4 training format exactly.

Root KV context mirrors live SessionStore.items (which already reflects client
folds and item deletions) with block-level prefix KV and GDN state reuse. Branch
views prefill only the assistant generation prompt on private tail blocks and
decode autoregressively through SharedCacheAsyncLLM. Imported only on hosts with
torch and NPU accelerator libraries installed.
"""

from __future__ import annotations

import asyncio
import difflib
import importlib.util
import logging
import os
import sys
from collections.abc import Sequence
from types import ModuleType
from typing import Protocol
from uuid import uuid4

from sglang_omni.agent.adapters.qwen4_tool_stream import (
    Qwen4StreamParser,
    StreamTokenIds,
    ToolParseResult,
    build_qwen4_messages,
    normalize_chat_tools,
)
from sglang_omni.agent.adapters.shared_cache_backend import SharedCacheAgentBackend
from sglang_omni.agent.backend import AgentStreamSink
from sglang_omni.agent.session import SessionState
from sglang_omni.agent.tool_parser import TextSegment, ToolCallSegment
from sglang_omni.scheduling.shared_cache_async_frontend import SharedCacheAsyncLLM
from sglang_omni.scheduling.shared_cache_scheduler import (
    SharedCacheBlock,
    SharedCacheContext,
    SharedCacheSamplingParams,
    SharedCacheView,
)

logger = logging.getLogger(__name__)

DEFAULT_ROOT_CHUNK_TOKENS = 2048
CUA_SYSTEM_ADDENDUM = """[Execution Rules for Tool Use]
1. Control macOS ONLY by emitting <tool_call> blocks. NEVER describe an action in speech instead of calling its tool in the same response.
2. Use ONLY exact tool names from <tools>. There is no click or open_app tool: to press a button or menu item use element_action with action="press", observation_id, and element_id from the latest observe output.
3. Always call observe first and re-observe after UI changes. Always pass fresh observation_id and element_id values copied exactly from the latest observe result.
4. Be fast and silent while acting: when emitting a tool call, output ONLY the tool call block (no spoken preface, no explanation text). Speak in short English (one sentence max) ONLY when the user explicitly asks you to say something aloud or answer a question.
5. When the task goal is achieved, call finish_task promptly. If you need to confirm completion aloud, keep it to one short sentence and call finish_task."""


class Qwen4TokenizerLike(Protocol):
    def tokenize_segment(
        self, text: str, *, allow_special: bool = False
    ) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], **kwargs: object) -> str: ...

    def encode(self, text: str, add_special_tokens: bool = False) -> Sequence[int]: ...


class ChatEncoderLike(Protocol):
    def render_tokens(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None = None,
        **kwargs: object,
    ) -> list[int]: ...


class OfficialParseLike(Protocol):
    def __call__(
        self, token_ids: Sequence[int], tokenizer: object
    ) -> dict[str, object]: ...


class SnapshotProvider(Protocol):
    async def __call__(self, session_id: str) -> SessionState: ...


def load_official_qwen4_module(model_path: str) -> ModuleType:
    path = os.path.join(model_path, "encoding_qwen4.py")
    spec = importlib.util.spec_from_file_location(
        "qwen4_official_encoding_runtime", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load official Qwen4 encoder at {path}")
    else:
        pass
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def single_control_token_id(tokenizer: Qwen4TokenizerLike, tag: str) -> int:
    ids = tokenizer.tokenize_segment(tag, allow_special=True)
    if len(ids) != 1:
        raise RuntimeError(f"Control tag {tag} must encode to one token, got {ids}")
    else:
        pass
    return int(ids[0])


class Qwen4SharedCacheBackend(SharedCacheAgentBackend):
    """AgentBackend speaking Qwen4 native chat/tool protocol over SharedCache."""

    def __init__(
        self,
        llm: SharedCacheAsyncLLM,
        tokenizer: Qwen4TokenizerLike,
        model_path: str,
        max_new_tokens: int = 768,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 20,
        reasoning_effort: str = "low",
        root_chunk_tokens: int = DEFAULT_ROOT_CHUNK_TOKENS,
    ) -> None:
        super().__init__(
            llm,
            tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        self.qwen_tokenizer = tokenizer
        self.model_path = model_path
        self.reasoning_effort = reasoning_effort
        self.root_chunk_tokens = max(256, root_chunk_tokens)
        self.sampling_params = SharedCacheSamplingParams(
            temperature=temperature, top_p=top_p, top_k=top_k
        )

        module = load_official_qwen4_module(model_path)
        encoder_cls = module.Qwen4ChatEncoder
        encoder_instance: ChatEncoderLike = encoder_cls(tokenizer)
        self.encoder = encoder_instance
        self.official_parse: OfficialParseLike = module.parse_assistant_response_ids

        self.control_ids = StreamTokenIds(
            think_open=single_control_token_id(tokenizer, "<think>"),
            think_close=single_control_token_id(tokenizer, "</think>"),
            tool_open=single_control_token_id(tokenizer, "<tool_call>"),
            tool_close=single_control_token_id(tokenizer, "</tool_call>"),
            im_end=single_control_token_id(tokenizer, "<|im_end|>"),
            endoftext=single_control_token_id(tokenizer, "<|endoftext|>"),
        )
        self.stop_token_ids = tuple(
            sorted({self.control_ids.im_end, self.control_ids.endoftext})
        )
        self.gen_prompt_ids: list[int] = list(
            self.encoder.render_tokens(
                [],
                tools=None,
                add_generation_prompt=True,
                reasoning_effort=self.reasoning_effort,
            )
        )
        self.chat_tools: list[dict[str, object]] = []
        self.allowed_tool_names: set[str] = set()
        self.cua_system_addendum = CUA_SYSTEM_ADDENDUM
        self.extra_instructions = ""
        self.snapshot_provider: SnapshotProvider | None = None
        self.last_root_ids: dict[str, list[int]] = {}
        self.stats: dict[str, int] = {
            "root_prefills": 0,
            "root_blocks_reused": 0,
            "turns_generated": 0,
            "tokens_decoded": 0,
            "actions_emitted": 0,
            "invalid_drafts": 0,
            "stale_skips": 0,
            "tool_names_normalized": 0,
        }

    def normalize_tool_name(self, raw_name: str) -> str:
        if raw_name in self.allowed_tool_names:
            return raw_name
        else:
            pass
        if not self.allowed_tool_names:
            return raw_name
        else:
            pass

        close = difflib.get_close_matches(
            raw_name, sorted(self.allowed_tool_names), n=1, cutoff=0.8
        )
        if close:
            self.stats["tool_names_normalized"] += 1
            logger.warning(
                f"[ToolNameFix] normalized unknown tool {raw_name!r} -> {close[0]!r}"
            )
            return close[0]
        else:
            return raw_name

    async def configure_tools(
        self,
        session_id: str,
        tools: list[dict[str, object]],
        instructions: str,
    ) -> None:
        self.chat_tools = normalize_chat_tools(tools)
        self.allowed_tool_names = {
            str(t.get("name"))
            for t in tools
            if isinstance(t.get("name"), str) and t.get("name")
        }
        self.extra_instructions = instructions
        self.last_root_ids.pop(session_id, None)
        logger.info(
            f"[Qwen4Backend] configure_tools session={session_id} "
            f"tools={len(self.chat_tools)} instructions_chars={len(instructions)} "
            f"reasoning_effort={self.reasoning_effort}"
        )

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        return self.qwen_tokenizer.decode(list(token_ids), skip_special_tokens=True)

    def parse_tool_tokens(self, token_ids: Sequence[int]) -> list[ToolParseResult]:
        wrapped = [
            self.control_ids.tool_open,
            *token_ids,
            self.control_ids.tool_close,
        ]
        parsed = self.official_parse(wrapped, self.qwen_tokenizer)
        out: list[ToolParseResult] = []
        raw_calls = parsed.get("tool_calls")
        if isinstance(raw_calls, list):
            for entry in raw_calls:
                if isinstance(entry, dict):
                    name = entry.get("name")
                    args = entry.get("arguments")
                    if isinstance(name, str) and name:
                        arguments = dict(args) if isinstance(args, dict) else {}
                        out.append(ToolParseResult(name=name, arguments=arguments))
                    else:
                        pass
                else:
                    pass
        else:
            pass
        return out

    async def append_observation(
        self, view_id: str, observation_id: str, frame_id: str, text: str
    ) -> None:
        # Root KV is rendered from SessionStore.items before each turn instead.
        return None

    async def flush_committed_block(self, view_id: str, state_version: int) -> None:
        # Root KV is synchronized from canonical SessionStore.items per turn.
        return None

    async def sync_root_from_state(
        self, session_id: str, state: SessionState
    ) -> list[SharedCacheBlock]:
        root_key = f"{session_id}:root"
        messages = build_qwen4_messages(
            state, self.extra_instructions, self.cua_system_addendum
        )
        ids = list(
            self.encoder.render_tokens(
                messages,
                tools=self.chat_tools,
                add_generation_prompt=False,
                reasoning_effort=self.reasoning_effort,
                preserve_thinking=True,
            )
        )
        old_blocks = list(self.view_blocks.get(root_key, []))
        if old_blocks and self.last_root_ids.get(session_id) == ids:
            return old_blocks
        else:
            pass

        chunks: list[list[int]] = []
        for start in range(0, len(ids), self.root_chunk_tokens):
            chunks.append(ids[start : start + self.root_chunk_tokens])
        if not chunks:
            chunks.append([self.control_ids.im_end])
        else:
            pass

        chain: list[SharedCacheBlock] = []
        prefix_reuse_ok = True
        for idx, chunk in enumerate(chunks):
            if (
                prefix_reuse_ok
                and idx < len(old_blocks)
                and list(old_blocks[idx].token_ids) == chunk
            ):
                chain.append(old_blocks[idx])
                self.stats["root_blocks_reused"] += 1
                continue
            else:
                prefix_reuse_ok = False

            new_block = await self.llm.create_block()
            await asyncio.wait_for(
                asyncio.shield(
                    self.llm.prefill_block(
                        chunk,
                        cache_view=SharedCacheView(chain),
                        write_to=new_block,
                        return_logits=False,
                    )
                ),
                timeout=120.0,
            )
            chain.append(new_block)
            self.stats["root_prefills"] += 1
            self.track_block(new_block, session_id)

        self.view_blocks[root_key] = chain
        self.last_root_ids[session_id] = ids

        referenced_ids = {id(b) for blocks in self.view_blocks.values() for b in blocks}
        for old_b in old_blocks:
            if id(old_b) in referenced_ids:
                continue
            else:
                pass
            self.allocated_blocks.get(session_id, {}).pop(id(old_b), None)
            try:
                await self.llm.free_block(old_b)
            except RuntimeError:
                self.track_block(old_b, session_id)
        return chain

    async def generate(
        self, view_id: str, input_text: str, epoch: int, sink: AgentStreamSink
    ) -> None:
        if view_id in self.tombstoned_views:
            self.stats["stale_skips"] += 1
            return
        else:
            pass
        session_id = self.session_for_view(view_id)
        if not session_id or self.snapshot_provider is None:
            raise RuntimeError(
                "Qwen4SharedCacheBackend requires session_id view and snapshot_provider"
            )
        else:
            pass

        snapshot = await self.snapshot_provider(session_id)
        if snapshot.current_epoch != epoch:
            self.stats["stale_skips"] += 1
            return
        else:
            pass

        root_blocks = await self.sync_root_from_state(session_id, snapshot)

        fresh_snapshot = await self.snapshot_provider(session_id)
        if fresh_snapshot.current_epoch != epoch:
            self.stats["stale_skips"] += 1
            return
        else:
            pass

        prior_branch_blocks = self.view_blocks.get(view_id, [])
        out_block = (
            prior_branch_blocks[-1]
            if prior_branch_blocks
            else await self.llm.create_block()
        )
        blocks = [*root_blocks, out_block]
        self.view_blocks[view_id] = blocks
        self.track_block(out_block, session_id)

        prompt_out = await asyncio.wait_for(
            asyncio.shield(
                self.llm.prefill_block(
                    self.gen_prompt_ids,
                    cache_view=SharedCacheView(root_blocks),
                    write_to=out_block,
                    return_logits=True,
                )
            ),
            timeout=120.0,
        )
        if prompt_out.logits is None:
            raise RuntimeError("Generation prompt prefill returned no logits")
        else:
            pass

        parser = Qwen4StreamParser(
            self.control_ids,
            self.decode_ids,
            self.parse_tool_tokens,
            reasoning_effort=self.reasoning_effort,
        )
        tok = int(
            await self.llm.sample(
                prompt_out.logits,
                temperature=self.sampling_params.temperature,
                top_p=self.sampling_params.top_p,
                top_k=self.sampling_params.top_k,
            )
        )
        steps = 0
        ctx = SharedCacheContext(
            cache_view=SharedCacheView(blocks), output_block=out_block
        )
        while steps < self.max_new_tokens and tok not in self.stop_token_ids:
            steps += 1
            self.stats["tokens_decoded"] += 1
            for seg in parser.feed(tok):
                if isinstance(seg, TextSegment):
                    await sink.emit_text(seg.text, epoch)
                elif isinstance(seg, ToolCallSegment):
                    self.stats["actions_emitted"] += 1
                    clean_name = self.normalize_tool_name(seg.name)
                    await sink.emit_action(
                        clean_name,
                        seg.arguments_json,
                        f"act_{uuid4().hex}",
                        f"call_{uuid4().hex}",
                        epoch,
                    )
                else:
                    pass
            if parser.done:
                break
            else:
                pass
            tok = int(
                await asyncio.wait_for(
                    asyncio.shield(
                        self.llm.decode_step(
                            ctx,
                            input_id=tok,
                            sampling_params=self.sampling_params,
                        )
                    ),
                    timeout=60.0,
                )
            )

        for seg in parser.finish():
            if isinstance(seg, TextSegment):
                await sink.emit_text(seg.text, epoch)
            else:
                pass
        self.stats["invalid_drafts"] += len(parser.invalid_drafts)
        self.stats["turns_generated"] += 1
        full_text = "".join(parser.text_parts)
        logger.info(
            f"[Qwen4Turn] session={session_id} epoch={epoch} steps={steps} "
            f"reasoning_tokens={parser.reasoning_token_count} "
            f"actions={parser.tool_calls_emitted} "
            f"invalid_drafts={len(parser.invalid_drafts)} "
            f"text={full_text[:240]!r} "
            f"invalid_preview={parser.invalid_drafts[:2]!r}"
        )
