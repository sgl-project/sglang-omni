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
MONOLOGUE_PREFIXES: tuple[str, ...] = (
    "the user",
    "let me",
    "i need",
    "i will",
    "i should",
    "first,",
    "looking at",
    "okay, i",
    "to solve",
    "the task",
)
CUA_SYSTEM_ADDENDUM = """[Execution Rules for Tool Use]
0. User text may come from ASR. NEVER write analysis, plans, or "The user..." narration as plain text.
1. Control macOS ONLY via <tool_call> blocks, ONE tool call per turn. When acting, your FIRST token must be <tool_call>. NEVER write text before or after <tool_call>.
2. The runtime automatically binds the freshest observation_id. Snapshots show observation_id as "auto"; NEVER write observation_id in your tool calls.
3. Exact formats (follow tags and newlines literally):
Press an element (only element_id and action):
<tool_call>
<function=element_action>
<parameter=element_id>
64
</parameter>
<parameter=action>
press
</parameter>
</function>
</tool_call>
Write or replace text in a text field (set_value replaces the ENTIRE field directly — never select text or press keys first). For a note headed H with items on separate lines below, put ONLY the exact phrases on their own lines (no connecting words, no periods, no quotes, no bullets):
<tool_call>
<function=element_action>
<parameter=element_id>
6
</parameter>
<parameter=action>
set_value
</parameter>
<parameter=value>
Heading Here
First Item
Second Item
Third Item
</parameter>
</function>
</tool_call>
New note shortcut in Stickies (modifiers is REQUIRED for shortcuts — a bare letter key without modifiers types that letter into whatever field is focused!):
<tool_call>
<function=press_key>
<parameter=key>
n
</parameter>
<parameter=modifiers>
["cmd"]
</parameter>
</function>
</tool_call>
Observe with empty body (NEVER pass max_depth or any parameter):
<tool_call>
<function=observe>
</function>
</tool_call>
Finish with empty body when goal is verified:
<tool_call>
<function=finish_task>
</function>
</tool_call>
4. Verify UI by reading the # AX4 BEGIN snapshot already attached at the end of the latest tool result (action results include a fresh snapshot). Act on that newest snapshot immediately within 15s. Only call observe when the latest tool result has no # AX4 snapshot or reports STALE_OBSERVATION. Never call observe twice in a row. Any element marked editable=true has a writable AXValue, so set_value works on it even if its actions list shows only AXShowMenu. Include value ONLY for set_value, never for press.
5. To open/focus an app use activate_app with bundle_id (e.g. com.apple.Stickies). NEVER type into or modify existing notes that are not the new note you created. Once a new Untitled note with an empty AXTextArea (editable=true) is open, do NOT create or press New Note again — immediately set_value the exact phrases on separate lines (title phrase on line 1 with natural Title Case, each listed item phrase on its own line below it). To fix text later, call set_value again with the full corrected text (no Cmd+A, no select). For window Float on Top: open the Window menu bar item via element_action press, read items in the next snapshot, and press "Float on Top" only if not checked (value shows a checkmark when checked; keep Translucent unchecked).
6. Be silent while acting (no spoken preface). Speak briefly in English ONLY when answering a user's spoken question with no tool call. Call finish_task once done and keep working if its result does not say accepted=true."""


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
            "monologue_early_cuts": 0,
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
        last_draft_text = ""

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
                    decode_blocks, out_block, logits, force_tool_open=attempt > 0
                )
                total_steps += steps
                last_invalid_count = len(parser.invalid_drafts)
                self.stats["invalid_drafts"] += last_invalid_count
                last_draft_text = "".join(parser.text_parts).strip()[:160]

                clean_calls = []
                force_initial_observe = False
                for n, args in raw_calls[:1]:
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
                monologue_too_long = parser.monologue_cut or (
                    not raw_calls and not parser.invalid_drafts and len(full_text) > 220
                )
                if validated:
                    for v_name, v_args_json in validated[:1]:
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
                            "INTERNAL FEEDBACK: Plain-text narration is forbidden here and was cut off. "
                            "The <tool_call> tag is already open for you: emit <function=NAME> and its "
                            "<parameter=...> lines immediately with NO prose. To write text into an editable "
                            "field use element_action with action=set_value and parameter value."
                        )
                    else:
                        last_feedback = (
                            build_retry_feedback(
                                err or "Unknown tool draft validation failure",
                                self.tool_schemas,
                                default_observation_id=latest_obs_id,
                            )
                            + "\nNote: <tool_call> is already open; emit <function=...> directly."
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
                f"text={(''.join(emitted_text_parts) or last_draft_text)[:240]!r}"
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
        force_tool_open: bool = False,
    ) -> tuple[Qwen4StreamParser, list[tuple[str, dict[str, object]]], int]:
        parser = Qwen4StreamParser(
            self.control_ids,
            self.decode_ids,
            self.parse_tool_tokens,
            reasoning_effort=self.reasoning_effort,
        )
        raw_calls: list[tuple[str, dict[str, object]]] = []
        if force_tool_open:
            tok = self.control_ids.tool_open
        else:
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
        got_complete_tool = False
        while steps < self.max_new_tokens and tok not in self.stop_token_ids:
            steps += 1
            self.stats["tokens_decoded"] += 1
            if parser.in_tool and (
                tok == self.control_ids.tool_open or len(parser.buf) > 88
            ):
                self.stats["monologue_early_cuts"] += 1
                parser.monologue_cut = True
                break
            else:
                pass
            for seg in parser.feed(tok):
                if isinstance(seg, ToolCallSegment):
                    try:
                        decoded_args = json.loads(seg.arguments_json)
                    except json.JSONDecodeError:
                        decoded_args = {}
                    if isinstance(decoded_args, dict):
                        raw_calls.append((seg.name, decoded_args))
                        got_complete_tool = True
                    else:
                        pass
                else:
                    pass
            if parser.done or got_complete_tool:
                break
            else:
                pass
            if not parser.in_tool and parser.tool_calls_emitted == 0:
                spoken_so_far = "".join(parser.text_parts)
                stripped_low = spoken_so_far.lstrip().lower()
                hit_mono_prefix = len(spoken_so_far) >= 56 and (
                    stripped_low.startswith(MONOLOGUE_PREFIXES)
                )
                if len(spoken_so_far) > 220 or hit_mono_prefix:
                    self.stats["monologue_early_cuts"] += 1
                    parser.monologue_cut = True
                    break
                else:
                    pass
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
            if isinstance(seg, ToolCallSegment) and not got_complete_tool:
                decoded_args = json.loads(seg.arguments_json)
                if isinstance(decoded_args, dict):
                    raw_calls.append((seg.name, decoded_args))
                else:
                    pass
            else:
                pass
        return parser, raw_calls, steps
