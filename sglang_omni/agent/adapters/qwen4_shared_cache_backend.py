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
import importlib.util
import json
import logging
import os
import sys
import time
from collections.abc import Sequence
from types import ModuleType
from typing import Protocol
from uuid import uuid4

from sglang_omni.agent.adapters.qwen4_tool_stream import (
    Qwen4StreamParser,
    StreamTokenIds,
    ToolParseResult,
    build_model_facing_tools,
    build_qwen4_messages,
    build_retry_feedback,
    extract_latest_observation_id,
    parse_tool_body_lenient,
    repair_tool_call_by_args,
    resolve_tool_name,
    sentence_chunks,
    validate_parsed_tool_calls,
)
from sglang_omni.agent.adapters.shared_cache_backend import SharedCacheAgentBackend
from sglang_omni.agent.backend import AgentStreamSink
from sglang_omni.agent.session import ItemKind, SessionState
from sglang_omni.agent.tool_parser import ToolCallSegment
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
0. User text often comes from ASR speech recognition and may contain phonetic/homophone mistakes on item names in lists. Infer plausible words by context and sound similarity, and act immediately: NEVER write analysis or planning sentences in plain text outside <tool_call>.
1. Control macOS ONLY via <tool_call> blocks. NEVER describe an action in speech instead of calling its tool. Use exact tool names from <tools>.
2. The runtime automatically binds the latest observation_id for you. NEVER write observation_id in your tool calls. Only give element_id and action (and value for set_value).
3. Exact format (follow tags and newlines literally):
<tool_call>
<function=element_action>
<parameter=element_id>
12
</parameter>
<parameter=action>
press
</parameter>
</function>
</tool_call>
For observe call with empty body:
<tool_call>
<function=observe>
</function>
</tool_call>
4. Tool results may already include a fresh # AX4 BEGIN screen snapshot (often appended automatically after an action). If the newest tool result already shows the elements you need, act on them immediately WITHOUT calling observe again. Only call observe when you have no fresh snapshot or after a stale-observation error. Use element_action action="set_value" with parameter value to set text (including newlines) in one fast call instead of typing long text. Snapshots expire in 15s.
5. To open/focus a macOS app use activate_app with bundle_id (e.g. com.apple.Stickies). Keep elements on top via Window menu or floating option when asked.
6. Be silent and fast while acting: output ONLY the <tool_call> block with NO spoken preface text. Speak aloud briefly in English ONLY when answering a user's spoken question. Call finish_task once the goal is achieved."""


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
        self.tool_schemas: dict[str, dict[str, object]] = {}
        self.max_internal_retries = 2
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
            "internal_schema_retries": 0,
            "schema_rejected_after_retries": 0,
            "forced_initial_observe": 0,
            "empty_turn_fallbacks": 0,
        }

    async def configure_tools(
        self,
        session_id: str,
        tools: list[dict[str, object]],
        instructions: str,
    ) -> None:
        self.chat_tools = build_model_facing_tools(tools)
        self.tool_schemas = {}
        for entry in tools:
            name = entry.get("name")
            params = entry.get("parameters")
            if isinstance(name, str) and name:
                self.tool_schemas[name] = (
                    dict(params)
                    if isinstance(params, dict)
                    else {"type": "object", "properties": {}}
                )
            else:
                pass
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
        try:
            parsed = self.official_parse(wrapped, self.qwen_tokenizer)
        except ValueError:
            inner_text = self.decode_ids(token_ids)
            full_text = self.decode_ids(wrapped)
            return parse_tool_body_lenient(inner_text, full_text)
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

    def root_token_ids(self, state: SessionState) -> list[int]:
        messages = build_qwen4_messages(
            state, self.extra_instructions, self.cua_system_addendum
        )
        return list(
            self.encoder.render_tokens(
                messages,
                tools=self.chat_tools,
                add_generation_prompt=False,
                reasoning_effort=self.reasoning_effort,
                preserve_thinking=True,
            )
        )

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

        root_ids = self.root_token_ids(snapshot)
        latest_obs_id = extract_latest_observation_id(snapshot)
        prompt_all = root_ids + list(self.gen_prompt_ids)

        prior_branch_blocks = self.view_blocks.get(view_id, [])
        out_block = (
            prior_branch_blocks[-1]
            if prior_branch_blocks
            else await self.llm.create_block()
        )
        self.track_block(out_block, session_id)
        decode_blocks = [out_block]

        t_pre0 = time.perf_counter()
        prefill_s = 0.0
        last_feedback = ""
        total_steps = 0
        emitted_actions_this_turn = 0
        emitted_text_parts: list[str] = []
        last_invalid_count = 0

        try:
            for attempt in range(self.max_internal_retries + 1):
                if attempt == 0:
                    logits = None
                    for s_idx in range(0, len(prompt_all), self.root_chunk_tokens):
                        chunk = prompt_all[s_idx : s_idx + self.root_chunk_tokens]
                        is_last = s_idx + self.root_chunk_tokens >= len(prompt_all)
                        prompt_out = await asyncio.wait_for(
                            asyncio.shield(
                                self.llm.prefill_block(
                                    chunk,
                                    cache_view=None,
                                    write_to=out_block,
                                    return_logits=is_last,
                                )
                            ),
                            timeout=120.0,
                        )
                        if is_last:
                            logits = prompt_out.logits
                        else:
                            pass
                    prefill_s = time.perf_counter() - t_pre0
                else:
                    fb_ids = list(
                        self.encoder.render_tokens(
                            [{"role": "user", "content": last_feedback}],
                            tools=None,
                            add_generation_prompt=True,
                            reasoning_effort=self.reasoning_effort,
                        )
                    )
                    fb_out = await asyncio.wait_for(
                        asyncio.shield(
                            self.llm.prefill_block(
                                fb_ids,
                                cache_view=None,
                                write_to=out_block,
                                return_logits=True,
                            )
                        ),
                        timeout=120.0,
                    )
                    logits = fb_out.logits

                if logits is None:
                    raise RuntimeError("Generation prefill returned no logits")
                else:
                    pass

                parser, raw_calls, steps = await self.run_decode_attempt(
                    decode_blocks, out_block, logits
                )
                total_steps += steps
                last_invalid_count = len(parser.invalid_drafts)
                self.stats["invalid_drafts"] += last_invalid_count

                clean_calls = []
                force_initial_observe = False
                for n, args in raw_calls:
                    resolved_name = resolve_tool_name(n, sorted(self.tool_schemas))
                    r_name, r_args = repair_tool_call_by_args(resolved_name, args)
                    if (
                        latest_obs_id is None
                        and r_name in self.tool_schemas
                        and isinstance(self.tool_schemas[r_name].get("required"), list)
                        and "observation_id" in self.tool_schemas[r_name]["required"]
                        and "observation_id" not in r_args
                        and "observe" in self.tool_schemas
                    ):
                        force_initial_observe = True
                    else:
                        pass
                    clean_calls.append((r_name, r_args))
                if force_initial_observe and "observe" in self.tool_schemas:
                    clean_calls = [("observe", {})]
                    self.stats["forced_initial_observe"] += 1
                    logger.info(
                        f"[Qwen4Gate] no snapshot yet; replaced observation-less call with observe() on {session_id}"
                    )
                else:
                    pass
                validated: list[tuple[str, str]] = []
                err: str | None = None
                if clean_calls:
                    validated, err = validate_parsed_tool_calls(
                        clean_calls,
                        self.tool_schemas,
                        default_observation_id=latest_obs_id,
                    )
                else:
                    pass
                if not validated and err is None and parser.invalid_drafts:
                    err = "Malformed tool call: " + parser.invalid_drafts[0]
                else:
                    pass

                full_text = "".join(parser.text_parts).strip()
                monologue_too_long = (
                    not raw_calls and not parser.invalid_drafts and len(full_text) > 220
                )
                if validated:
                    if full_text and len(full_text) <= 220:
                        emitted_text_parts.append(full_text)
                        await sink.emit_text(full_text, epoch)
                    else:
                        pass
                    for v_name, v_args_json in validated:
                        self.stats["actions_emitted"] += 1
                        emitted_actions_this_turn += 1
                        await sink.emit_action(
                            v_name,
                            v_args_json,
                            f"act_{uuid4().hex}",
                            f"call_{uuid4().hex}",
                            epoch,
                        )
                    break
                elif (
                    not raw_calls
                    and not parser.invalid_drafts
                    and not monologue_too_long
                ):
                    for chunk in sentence_chunks(full_text):
                        emitted_text_parts.append(chunk)
                        await sink.emit_text(chunk, epoch)
                    break
                else:
                    if monologue_too_long:
                        last_feedback = (
                            "INTERNAL FEEDBACK: Do NOT write analysis or thoughts as plain text. "
                            "Emit the next valid <tool_call> block immediately with no prose, "
                            "or at most one very short spoken sentence under 15 words."
                        )
                    else:
                        last_feedback = build_retry_feedback(
                            err or "Unknown tool draft validation failure",
                            self.tool_schemas,
                            default_observation_id=latest_obs_id,
                        )
                    if attempt < self.max_internal_retries:
                        self.stats["internal_schema_retries"] += 1
                        logger.warning(
                            f"[Qwen4Retry] session={session_id} attempt={attempt + 1} "
                            f"retrying invalid draft: {(err or '')[:180]}"
                        )
                        continue
                    else:
                        self.stats["schema_rejected_after_retries"] += 1
                        logger.warning(
                            f"[Qwen4Retry] giving up after retries session={session_id}: "
                            f"{(err or '')[:200]}"
                        )
                        break

            if (
                emitted_actions_this_turn == 0
                and not "".join(emitted_text_parts).strip()
            ):
                self.stats["empty_turn_fallbacks"] += 1
                has_prior_tools = any(
                    it.item_type == ItemKind.FUNCTION_CALL for it in snapshot.items
                )
                if has_prior_tools and "observe" in self.tool_schemas:
                    logger.warning(
                        f"[Qwen4Guard] empty turn after retries -> safe observe() fallback on {session_id}"
                    )
                    await sink.emit_action(
                        "observe",
                        "{}",
                        f"act_{uuid4().hex}",
                        f"call_{uuid4().hex}",
                        epoch,
                    )
                    emitted_actions_this_turn = 1
                else:
                    fallback_line = "Let me check the current window first."
                    logger.warning(
                        f"[Qwen4Guard] empty turn -> spoken fallback line on {session_id}"
                    )
                    await sink.emit_text(fallback_line, epoch)
                    emitted_text_parts.append(fallback_line)
            else:
                pass

            self.stats["turns_generated"] += 1
            decode_s = (time.perf_counter() - t_pre0) - prefill_s
            logger.info(
                f"[Qwen4Turn] session={session_id} epoch={epoch} steps={total_steps} "
                f"prompt_tokens={len(prompt_all)} prefill_s={prefill_s:.2f} "
                f"decode_s={decode_s:.2f} actions={emitted_actions_this_turn} "
                f"invalid_drafts={last_invalid_count} "
                f"text={''.join(emitted_text_parts)[:240]!r}"
            )
        finally:
            self.view_blocks.pop(view_id, None)
            self.allocated_blocks.get(session_id, {}).pop(id(out_block), None)
            try:
                await self.llm.free_block(out_block)
            except RuntimeError:
                self.track_block(out_block, session_id)

    async def run_decode_attempt(
        self,
        decode_blocks: list[SharedCacheBlock],
        out_block: SharedCacheBlock,
        logits: object,
    ) -> tuple[Qwen4StreamParser, list[tuple[str, dict[str, object]]], int]:
        parser = Qwen4StreamParser(
            self.control_ids,
            self.decode_ids,
            self.parse_tool_tokens,
            reasoning_effort=self.reasoning_effort,
        )
        raw_calls: list[tuple[str, dict[str, object]]] = []
        tok = int(
            await self.llm.sample(
                logits,
                temperature=self.sampling_params.temperature,
                top_p=self.sampling_params.top_p,
                top_k=self.sampling_params.top_k,
            )
        )
        steps = 0
        ctx = SharedCacheContext(
            cache_view=SharedCacheView(decode_blocks), output_block=out_block
        )
        while steps < self.max_new_tokens and tok not in self.stop_token_ids:
            steps += 1
            self.stats["tokens_decoded"] += 1
            for seg in parser.feed(tok):
                if isinstance(seg, ToolCallSegment):
                    try:
                        decoded_args = json.loads(seg.arguments_json)
                    except json.JSONDecodeError:
                        decoded_args = {}
                    if isinstance(decoded_args, dict):
                        raw_calls.append((seg.name, decoded_args))
                    else:
                        pass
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
            if isinstance(seg, ToolCallSegment):
                decoded_args = json.loads(seg.arguments_json)
                if isinstance(decoded_args, dict):
                    raw_calls.append((seg.name, decoded_args))
                else:
                    pass
            else:
                pass
        return parser, raw_calls, steps
