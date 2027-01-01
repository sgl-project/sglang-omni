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
from collections.abc import Mapping, Sequence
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
    extract_unique_focused_editable_element_id,
    is_finish_accepted,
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

DEFAULT_ROOT_CHUNK_TOKENS = 4096
MAX_TAIL_TOKENS_BUDGET = 4050
NARRATION_WITHOUT_TOOL_MARKERS: tuple[str, ...] = (
    "task complete",
    "task is complete",
    "task has been completed",
    "let me ",
    "i'll ",
    "i will ",
    "i need to ",
    "now i ",
    "next, i",
    "has been created",
    "have been added",
    "are now added",
    "is now added",
    "is added",
    "are added",
    "now adding",
    "already added",
    "already created",
    "already pressed",
    "to confirm",
    "let's ",
    "i should ",
)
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
0. NEVER write analysis, plans, or narration as plain text. Copy content ONLY from the ORIGINAL user request message (never copy value strings from earlier tool calls in history, which may be wrong).
1. Output ONE <tool_call> per turn, starting with <tool_call> as your FIRST token. Be silent while acting (no spoken preface). Speak briefly in English ONLY to answer a user question with no tool. Finish with empty body only when done (keep working unless its result says accepted=true).
2. Runtime binds freshest observation_id automatically (shown as "auto"); NEVER write observation_id.
3. Exact XML templates (replace placeholder IDs 99/88 with real element_ids from the LATEST # AX4 snapshot):
Press (only element_id and action; NEVER include value):
<tool_call>
<function=element_action>
<parameter=element_id>
99
</parameter>
<parameter=action>
press
</parameter>
</function>
</tool_call>
Set text (element_id ALWAYS required first; value uses real newlines, one phrase per line; set_value replaces ENTIRE field; editable=true means writable; value only for set_value):
<tool_call>
<function=element_action>
<parameter=element_id>
88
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
Shortcut (modifiers required — a bare letter key without modifiers types into focused field):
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
Observe (empty body):
<tool_call>
<function=observe>
</function>
</tool_call>
Finish (empty body):
<tool_call>
<function=finish_task>
</function>
</tool_call>
4. Verify UI by reading the # AX4 BEGIN snapshot attached at the end of the latest tool result (auto-observe after actions only shows ~100 nodes and may be truncated=true). Act on it immediately within 15s. Hidden closed menu items are summarized to save space; open a menu bar item to see its items. If truncated=true and the exact control or menu bar item title you need (such as Window, View, or Format) is NOT visible, NEVER guess a different element_id — call observe with max_nodes=400 (or cursor=next_cursor) first. Otherwise only call observe when latest result has no # AX4 snapshot or says STALE_OBSERVATION, UNSTABLE_OBSERVATION, or AX_VERIFY_FAILED; NEVER observe twice in a row.
5. Procedure: activate_app for target app bundle_id. NEVER modify existing non-target notes. For a new sticky note: use the Cmd+N press_key template ONCE; once a new empty AXTextArea (editable=true) is open, do NOT press New Note or Cmd+N again. Immediately do ONE set_value on that AXTextArea whose value has real newlines with NO blank lines separating EVERY phrase taken from the USER's original request in EXACT spoken order: line 1 = heading phrase (Title Case), lines 2..N+1 = EVERY item phrase (Title Case, one per line — include ALL items especially middle ones, count them before emitting; no "and", "with", "remember", periods, quotes or bullets). Once AXTextArea shows the requested text, do NOT call show_menu or re-edit it — move directly to the next step. For spreadsheet range formatting (such as currency/decimals), after entering formulas select the target range in the Name Box (e.g. A2:A10 + Return) and use the Format menu or toolbar button instead of re-typing formulas. For moving files between elements use drag_drop (source_id/target_id), NOT drag (screen x/y). If set_value returns ok=true but an AXTextField or AXSearchField in # AX4 still shows empty or unchanged (common in SwiftUI search fields), do NOT repeat set_value — focus/press that field and call type_text. For menu toggle options (such as Float on Top): macOS AX4 does NOT reliably expose checkmarks on AXMenuItem toggles; open the parent menu bar item (e.g., Window) ONCE, press the requested toggle item ONCE, and treat ok=true as done — NEVER reopen the menu to check for a checkmark or press a toggle twice. As soon as all requested steps returned ok=true, call finish_task immediately. After finish_task returns accepted=true, do NOT call any tool — answer briefly in plain English that the task is done."""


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


class MtpRunnerLike(Protocol):
    num_draft_tokens: int

    def mtp_prefill(
        self,
        prompt_ids: Sequence[int],
        write_to: object,
        *,
        cache_view: Sequence[object] | None = None,
        prev_hc_block: object = None,
    ) -> int: ...

    def mtp_step(
        self,
        context: object,
        cur_token: int,
        *,
        num_draft_tokens: int | None = None,
    ) -> tuple[list[int], int, dict[str, object]]: ...

    def drop_hc(self, block: object) -> None: ...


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
        enable_prefix_cache: bool = True,
        max_think_tokens: int = 240,
        mtp_runner: MtpRunnerLike | None = None,
        vision_encoder: object = None,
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
        self.enable_prefix_cache = enable_prefix_cache
        self.max_think_tokens = max(32, max_think_tokens)
        self.mtp_runner = mtp_runner
        self.vision_encoder = vision_encoder
        self.pending_image_bytes: dict[str, bytes] = {}
        self.sampling_params = SharedCacheSamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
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
        nl_ids = tokenizer.tokenize_segment("\n", allow_special=False)
        self.newline_token_id: int | None = int(nl_ids[0]) if len(nl_ids) == 1 else None
        self.lease_refresh_threshold_s = 13.5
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
        self.session_prefix_cache: dict[
            tuple[str, str], tuple[list[int], SharedCacheBlock]
        ] = {}
        self.session_reasoning: dict[str, dict[str, str]] = {}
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
            "duplicate_tool_open_escaped": 0,
            "lease_refresh_observes": 0,
        }
        self.lease_refresh_pending: set[str] = set()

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
        await self.drop_session_prefix(session_id)
        logger.info(
            f"[Qwen4Backend] configure_tools session={session_id} "
            f"tools={len(self.chat_tools)} instructions_chars={len(instructions)} "
            f"reasoning_effort={self.reasoning_effort}"
        )

    def set_pending_image(self, session_id: str, image_bytes: bytes) -> None:
        if image_bytes:
            self.pending_image_bytes[session_id] = image_bytes
        else:
            self.pending_image_bytes.pop(session_id, None)

    def encode_turn_image(
        self, session_id: str, tail_tokens: list[int]
    ) -> tuple[list[int], object, object]:
        raw_bytes = self.pending_image_bytes.pop(session_id, None)
        encoder = self.vision_encoder
        if raw_bytes is None or not callable(encoder):
            return tail_tokens, None, None
        else:
            pass
        result = encoder(raw_bytes)
        if not isinstance(result, tuple) or len(result) != 3:
            return tail_tokens, None, None
        else:
            pass
        img_tokens, pixel_values, image_grid_thw = result
        if not img_tokens or pixel_values is None or image_grid_thw is None:
            return tail_tokens, None, None
        else:
            pass
        im_end = self.control_ids.im_end
        ins = len(tail_tokens)
        for idx in range(len(tail_tokens) - 1, -1, -1):
            if tail_tokens[idx] == im_end:
                ins = idx
                break
            else:
                pass
        updated = [*tail_tokens[:ins], *img_tokens, *tail_tokens[ins:]]
        return updated, pixel_values, image_grid_thw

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
        inner_text = self.decode_ids(token_ids)
        if len(out) == 1 and inner_text.count("<parameter=") > len(out[0].arguments):
            try:
                lenient = parse_tool_body_lenient(inner_text, self.decode_ids(wrapped))
            except ValueError:
                lenient = []
            if len(lenient) == 1 and len(lenient[0].arguments) > len(out[0].arguments):
                return lenient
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

    async def drop_session_prefix(self, session_id: str) -> None:
        stale_keys = [k for k in self.session_prefix_cache if k[0] == session_id]
        for key in stale_keys:
            entry = self.session_prefix_cache.pop(key, None)
            if entry is None:
                continue
            else:
                pass
            _, blk = entry
            if self.mtp_runner is not None:
                self.mtp_runner.drop_hc(blk)
            else:
                pass
            self.allocated_blocks.get(session_id, {}).pop(id(blk), None)
            try:
                await self.llm.free_block(blk)
            except RuntimeError:
                self.track_block(blk, session_id)

    async def close_session(self, session_id: str) -> None:
        self.session_reasoning.pop(session_id, None)
        await self.drop_session_prefix(session_id)
        await super().close_session(session_id)

    async def ensure_system_prefix_block(
        self,
        session_id: str,
        state: SessionState,
        full_prompt_ids: list[int],
        effort: str | None = None,
    ) -> tuple[SharedCacheBlock | None, list[int]]:
        if not self.enable_prefix_cache:
            return None, full_prompt_ids
        else:
            pass
        eff = effort if effort is not None else self.reasoning_effort
        instructions = state.instructions or self.extra_instructions
        if instructions and self.cua_system_addendum:
            sys_content = (
                instructions.rstrip() + "\n\n" + self.cua_system_addendum.strip()
            )
        else:
            sys_content = instructions or self.cua_system_addendum
        if not sys_content:
            return None, full_prompt_ids
        else:
            pass
        sys_ids = list(
            self.encoder.render_tokens(
                [{"role": "system", "content": sys_content}],
                tools=self.chat_tools,
                add_generation_prompt=False,
                reasoning_effort=eff,
                preserve_thinking=True,
            )
        )
        prefix_len = len(sys_ids)
        if (
            prefix_len < 64
            or prefix_len >= len(full_prompt_ids)
            or full_prompt_ids[:prefix_len] != sys_ids
        ):
            return None, full_prompt_ids
        else:
            pass
        cache_key = (session_id, eff)
        cached = self.session_prefix_cache.get(cache_key)
        if cached is not None and cached[0] == sys_ids:
            self.stats["root_blocks_reused"] += 1
            return cached[1], full_prompt_ids[prefix_len:]
        else:
            pass
        if cached is not None:
            self.session_prefix_cache.pop(cache_key, None)
            _, old_blk = cached
            self.allocated_blocks.get(session_id, {}).pop(id(old_blk), None)
            try:
                await self.llm.free_block(old_blk)
            except RuntimeError:
                self.track_block(old_blk, session_id)
        else:
            pass
        prefix_blk = await self.llm.create_block()
        self.track_block(prefix_blk, session_id)
        try:
            if self.mtp_runner is not None and prefix_len <= self.root_chunk_tokens:
                self.mtp_runner.mtp_prefill(sys_ids, prefix_blk)
            else:
                for s_idx in range(0, prefix_len, self.root_chunk_tokens):
                    chunk = sys_ids[s_idx : s_idx + self.root_chunk_tokens]
                    await asyncio.wait_for(
                        asyncio.shield(
                            self.llm.prefill_block(
                                chunk,
                                cache_view=None,
                                write_to=prefix_blk,
                                return_logits=False,
                            )
                        ),
                        timeout=120.0,
                    )
        except Exception:
            self.allocated_blocks.get(session_id, {}).pop(id(prefix_blk), None)
            try:
                await self.llm.free_block(prefix_blk)
            except RuntimeError:
                self.track_block(prefix_blk, session_id)
            raise
        self.session_prefix_cache[cache_key] = (sys_ids, prefix_blk)
        self.stats["root_prefills"] += 1
        return prefix_blk, full_prompt_ids[prefix_len:]

    def root_token_ids(self, state: SessionState) -> list[int]:
        messages = build_qwen4_messages(
            state,
            self.extra_instructions,
            self.cua_system_addendum,
            goal_recency_anchor=True,
            reasoning_by_call_id=self.session_reasoning.get(state.session_id),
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
        finish_accepted = is_finish_accepted(snapshot)
        latest_obs_id = extract_latest_observation_id(snapshot)
        focused_element_id = extract_unique_focused_editable_element_id(snapshot)
        active_gen_prompt_ids = (
            list(
                self.encoder.render_tokens(
                    [],
                    tools=None,
                    add_generation_prompt=True,
                    reasoning_effort="off",
                )
            )
            if finish_accepted
            else list(self.gen_prompt_ids)
        )
        prompt_all = root_ids + active_gen_prompt_ids

        prior_branch_blocks = self.view_blocks.get(view_id, [])
        turn_blocks: list[SharedCacheBlock] = []

        t_pre0 = time.perf_counter()
        prefill_s = 0.0
        last_feedback = ""
        total_steps = 0
        emitted_actions_this_turn = 0
        emitted_text_parts: list[str] = []
        last_invalid_count = 0
        last_draft_text = ""
        last_failed_preview = ""
        last_prompt_len = len(prompt_all)
        last_prefix_len = 0
        last_tail_len = len(prompt_all)
        raw_calls: list[tuple[str, dict[str, object]]] = []

        try:
            for attempt in range(self.max_internal_retries + 1):
                out_block = (
                    prior_branch_blocks[-1]
                    if attempt == 0 and prior_branch_blocks
                    else await self.llm.create_block()
                )
                if all(out_block is not b for b in turn_blocks):
                    turn_blocks.append(out_block)
                    self.track_block(out_block, session_id)
                else:
                    pass

                if attempt == 0:
                    cur_prompt = prompt_all
                else:
                    retry_messages = build_qwen4_messages(
                        snapshot,
                        self.extra_instructions,
                        self.cua_system_addendum,
                        goal_recency_anchor=True,
                        reasoning_by_call_id=self.session_reasoning.get(session_id),
                    )
                    if raw_calls:
                        retry_messages.append(
                            {
                                "role": "assistant",
                                "content": None,
                                "reasoning_content": "",
                                "tool_calls": [
                                    {
                                        "id": f"failed_{attempt}",
                                        "type": "function",
                                        "function": {
                                            "name": str(raw_calls[0][0]),
                                            "arguments": json.dumps(
                                                raw_calls[0][1],
                                                ensure_ascii=False,
                                            ),
                                        },
                                    }
                                ],
                            }
                        )
                    else:
                        retry_messages.append(
                            {
                                "role": "assistant",
                                "content": (last_failed_preview or "invalid draft")[
                                    :240
                                ],
                                "reasoning_content": "",
                            }
                        )
                    retry_messages.append({"role": "user", "content": last_feedback})
                    cur_prompt = list(
                        self.encoder.render_tokens(
                            retry_messages,
                            tools=self.chat_tools,
                            add_generation_prompt=True,
                            reasoning_effort="off",
                            preserve_thinking=True,
                        )
                    )
                last_prompt_len = len(cur_prompt)
                attempt_effort = self.reasoning_effort if attempt == 0 else "off"
                t_pfx0 = time.perf_counter()
                prefix_blk, tail_tokens = await self.ensure_system_prefix_block(
                    session_id, snapshot, cur_prompt, effort=attempt_effort
                )
                if prefix_blk is not None:
                    prefill_s += time.perf_counter() - t_pfx0
                    decode_blocks = [prefix_blk, out_block]
                    prefix_view = SharedCacheView([prefix_blk])
                    last_prefix_len = last_prompt_len - len(tail_tokens)
                else:
                    decode_blocks = [out_block]
                    prefix_view = None
                    last_prefix_len = 0
                last_tail_len = len(tail_tokens)
                if last_tail_len > MAX_TAIL_TOKENS_BUDGET:
                    gen_effort = "off" if finish_accepted else attempt_effort
                    for fb_turns, fb_chars in (
                        (8, 9000),
                        (8, 6500),
                        (6, 6500),
                        (6, 5000),
                        (4, 5000),
                        (2, 3500),
                    ):
                        tight_msgs = build_qwen4_messages(
                            snapshot,
                            self.extra_instructions,
                            self.cua_system_addendum,
                            goal_recency_anchor=True,
                            max_recent_turns=fb_turns,
                            max_ax4_chars=fb_chars,
                            reasoning_by_call_id=self.session_reasoning.get(session_id),
                        )
                        tight_prompt = list(
                            self.encoder.render_tokens(
                                tight_msgs,
                                tools=self.chat_tools,
                                add_generation_prompt=True,
                                reasoning_effort=gen_effort,
                                preserve_thinking=True,
                            )
                        )
                        prefix_blk, tail_tokens = await self.ensure_system_prefix_block(
                            session_id, snapshot, tight_prompt, effort=attempt_effort
                        )
                        last_prompt_len = len(tight_prompt)
                        last_tail_len = len(tail_tokens)
                        if prefix_blk is not None:
                            decode_blocks = [prefix_blk, out_block]
                            prefix_view = SharedCacheView([prefix_blk])
                            last_prefix_len = last_prompt_len - last_tail_len
                        else:
                            decode_blocks = [out_block]
                            prefix_view = None
                            last_prefix_len = 0
                        if last_tail_len <= MAX_TAIL_TOKENS_BUDGET:
                            logger.info(
                                f"[Qwen4Budget] tightened tail_tok={last_tail_len} "
                                f"(turns={fb_turns}, ax4_chars={fb_chars}) on {session_id}"
                            )
                            break
                        else:
                            pass
                else:
                    pass
                turn_pixel_values: object = None
                turn_image_grid: object = None
                if attempt == 0 and self.vision_encoder is not None:
                    tail_tokens, turn_pixel_values, turn_image_grid = (
                        self.encode_turn_image(session_id, tail_tokens)
                    )
                else:
                    pass
                has_image = (
                    turn_pixel_values is not None and turn_image_grid is not None
                )
                use_mtp = (
                    self.mtp_runner is not None
                    and attempt == 0
                    and not has_image
                    and len(tail_tokens) <= self.root_chunk_tokens
                )
                if use_mtp and self.mtp_runner is not None:
                    t_mp0 = time.perf_counter()
                    first_tok = self.mtp_runner.mtp_prefill(
                        tail_tokens,
                        out_block,
                        cache_view=[prefix_blk] if prefix_blk is not None else None,
                        prev_hc_block=prefix_blk,
                    )
                    prefill_s += time.perf_counter() - t_mp0
                    parser, raw_calls, steps = await self.run_decode_attempt_mtp(
                        decode_blocks,
                        out_block,
                        first_tok,
                        effort_override="off" if finish_accepted else None,
                        max_steps_override=80 if finish_accepted else None,
                    )
                    self.mtp_runner.drop_hc(out_block)
                else:
                    logits, dt_pre = await self.prefill_prompt_tokens(
                        tail_tokens,
                        out_block,
                        cache_view=prefix_view,
                        pixel_values=turn_pixel_values,
                        image_grid_thw=turn_image_grid,
                    )
                    prefill_s += dt_pre

                    parser, raw_calls, steps = await self.run_decode_attempt(
                        decode_blocks,
                        out_block,
                        logits,
                        force_tool_open=attempt > 0 and not finish_accepted,
                        effort_override="off" if finish_accepted else None,
                        max_steps_override=80 if finish_accepted else None,
                        temperature_override=0.45 if attempt > 0 else None,
                    )
                total_steps += steps
                last_invalid_count = len(parser.invalid_drafts)
                self.stats["invalid_drafts"] += last_invalid_count
                last_draft_text = "".join(parser.text_parts).strip()[:160]
                last_failed_preview = last_draft_text or (
                    parser.invalid_drafts[0] if parser.invalid_drafts else ""
                )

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
                    had_missing_eid = (
                        clean_calls[0][0] == "element_action"
                        and "element_id" not in clean_calls[0][1]
                        and "element" not in clean_calls[0][1]
                        and clean_calls[0][1].get("action") == "set_value"
                    )
                    validated, err = validate_parsed_tool_calls(
                        clean_calls,
                        self.tool_schemas,
                        default_observation_id=latest_obs_id,
                        default_focused_element_id=focused_element_id,
                    )
                    if validated and had_missing_eid and focused_element_id is not None:
                        logger.info(
                            f"[Qwen4Bind] auto-bound unique focused editable element_id="
                            f"{focused_element_id} on {session_id}"
                        )
                    else:
                        pass
                else:
                    pass
                if not validated and err is None and parser.invalid_drafts:
                    err = "Malformed tool call: " + parser.invalid_drafts[0]
                else:
                    pass

                full_text = "".join(parser.text_parts).strip()
                if finish_accepted:
                    dedup_sents: list[str] = []
                    for sent in sentence_chunks(full_text):
                        s_clean = sent.strip()
                        if s_clean and s_clean not in dedup_sents:
                            dedup_sents.append(s_clean)
                        else:
                            pass
                        if len(dedup_sents) >= 2:
                            break
                        else:
                            pass
                    final_reply = (
                        " ".join(dedup_sents)[:220]
                        if dedup_sents
                        else "Done. The task is complete."
                    )
                    logger.info(
                        f"[Qwen4Finish] accepted=true; emitting spoken completion "
                        f"with 0 tool calls on {session_id}"
                    )
                    for chunk in sentence_chunks(final_reply):
                        emitted_text_parts.append(chunk)
                        await sink.emit_text(chunk, epoch)
                    break
                else:
                    pass
                low_full = full_text.lower()
                narration_without_tool = (
                    not raw_calls
                    and not parser.invalid_drafts
                    and bool(full_text)
                    and "finish_task" in self.tool_schemas
                    and any(m in low_full for m in NARRATION_WITHOUT_TOOL_MARKERS)
                )
                monologue_too_long = (
                    parser.monologue_cut
                    or narration_without_tool
                    or (
                        not raw_calls
                        and not parser.invalid_drafts
                        and len(full_text) > 220
                    )
                )
                if validated:
                    turn_elapsed = time.perf_counter() - t_pre0
                    v_first_name = validated[0][0]
                    v_req = self.tool_schemas.get(v_first_name, {}).get("required")
                    needs_obs = isinstance(v_req, list) and ("observation_id" in v_req)
                    if (
                        turn_elapsed > self.lease_refresh_threshold_s
                        and needs_obs
                        and "observe" in self.tool_schemas
                        and session_id not in self.lease_refresh_pending
                    ):
                        self.lease_refresh_pending.add(session_id)
                        self.stats["lease_refresh_observes"] += 1
                        logger.info(
                            f"[Qwen4Lease] turn_s={turn_elapsed:.2f} > "
                            f"{self.lease_refresh_threshold_s:.1f}s on {v_first_name}; "
                            f"emitting observe() first on {session_id}"
                        )
                        await sink.emit_action(
                            "observe",
                            '{"max_nodes": 400}',
                            f"act_{uuid4().hex}",
                            f"call_{uuid4().hex}",
                            epoch,
                        )
                        emitted_actions_this_turn = 1
                        break
                    else:
                        pass
                    for v_name, v_args_json in validated[:1]:
                        self.lease_refresh_pending.discard(session_id)
                        self.stats["actions_emitted"] += 1
                        emitted_actions_this_turn += 1
                        out_args_json = v_args_json
                        if v_name == "observe":
                            try:
                                obs_args = json.loads(v_args_json)
                            except (json.JSONDecodeError, ValueError):
                                obs_args = {}
                            if (
                                isinstance(obs_args, dict)
                                and "cursor" not in obs_args
                                and "root_id" not in obs_args
                            ):
                                cur_max = obs_args.get("max_nodes")
                                if not isinstance(cur_max, int) or cur_max < 400:
                                    obs_args["max_nodes"] = 400
                                    out_args_json = json.dumps(
                                        obs_args, ensure_ascii=False
                                    )
                                else:
                                    pass
                            else:
                                pass
                        else:
                            pass
                        call_id = f"call_{uuid4().hex}"
                        think_note = parser.reasoning_text()[:320]
                        if think_note:
                            self.session_reasoning.setdefault(session_id, {})[
                                call_id
                            ] = think_note
                        else:
                            pass
                        await sink.emit_action(
                            v_name,
                            out_args_json,
                            f"act_{uuid4().hex}",
                            call_id,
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
                            "INTERNAL FEEDBACK: Do not narrate actions or claim 'Task complete' "
                            "in plain text without a tool call. Call exactly ONE tool now using "
                            "the exact schema — or call finish_task with empty body if every "
                            "requested step has already succeeded."
                        )
                    else:
                        last_feedback = build_retry_feedback(
                            err or "Unknown tool draft validation failure",
                            self.tool_schemas,
                            default_observation_id=latest_obs_id,
                        )
                    if attempt < self.max_internal_retries:
                        self.stats["internal_schema_retries"] += 1
                        raw_prev = self.qwen_tokenizer.decode(
                            list(parser.raw_ids[:40]),
                            skip_special_tokens=False,
                        )
                        logger.warning(
                            f"[Qwen4Retry] session={session_id} attempt={attempt + 1} "
                            f"retrying invalid draft: {(err or '')[:140]} "
                            f"mono_cut={parser.monologue_cut} raw={raw_prev!r}"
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
                last_fc_name = None
                for rec in reversed(snapshot.items):
                    if rec.item_type == ItemKind.FUNCTION_CALL:
                        last_fc_name = rec.tool_name
                        break
                    else:
                        pass
                if last_fc_name != "observe" and "observe" in self.tool_schemas:
                    logger.warning(
                        f"[Qwen4Guard] empty turn after retries (last={last_fc_name}) -> safe observe() fallback on {session_id}"
                    )
                    await sink.emit_action(
                        "observe",
                        '{"max_nodes": 400}',
                        f"act_{uuid4().hex}",
                        f"call_{uuid4().hex}",
                        epoch,
                    )
                    emitted_actions_this_turn = 1
                else:
                    fallback_line = "Let me check the current window and continue."
                    logger.warning(
                        f"[Qwen4Guard] empty turn after retries (last={last_fc_name}) -> spoken fallback on {session_id}"
                    )
                    await sink.emit_text(fallback_line, epoch)
                    emitted_text_parts.append(fallback_line)
            else:
                pass

            self.stats["turns_generated"] += 1
            decode_s = (time.perf_counter() - t_pre0) - prefill_s
            logger.info(
                f"[Qwen4Turn] session={session_id} epoch={epoch} steps={total_steps} "
                f"prompt_tokens={last_prompt_len} prefix_tok={last_prefix_len} "
                f"tail_tok={last_tail_len} prefill_s={prefill_s:.2f} "
                f"decode_s={decode_s:.2f} actions={emitted_actions_this_turn} "
                f"invalid_drafts={last_invalid_count} "
                f"text={(''.join(emitted_text_parts) or last_draft_text)[:240]!r}"
            )
        finally:
            self.view_blocks.pop(view_id, None)
            freed_ids: list[int] = []
            for blk in turn_blocks:
                if id(blk) not in freed_ids:
                    freed_ids.append(id(blk))
                    self.allocated_blocks.get(session_id, {}).pop(id(blk), None)
                    try:
                        await self.llm.free_block(blk)
                    except RuntimeError:
                        self.track_block(blk, session_id)
                else:
                    pass

    async def prefill_prompt_tokens(
        self,
        token_ids: list[int],
        out_block: SharedCacheBlock,
        cache_view: SharedCacheView | None = None,
        pixel_values: object = None,
        image_grid_thw: object = None,
    ) -> tuple[object, float]:
        t0 = time.perf_counter()
        logits: object = None
        if pixel_values is not None and image_grid_thw is not None:
            prompt_out = await asyncio.wait_for(
                asyncio.shield(
                    self.llm.prefill_block(
                        token_ids,
                        cache_view=cache_view,
                        write_to=out_block,
                        return_logits=True,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                    )
                ),
                timeout=120.0,
            )
            return prompt_out.logits, time.perf_counter() - t0
        else:
            pass
        for s_idx in range(0, len(token_ids), self.root_chunk_tokens):
            chunk = token_ids[s_idx : s_idx + self.root_chunk_tokens]
            is_last = s_idx + self.root_chunk_tokens >= len(token_ids)
            prompt_out = await asyncio.wait_for(
                asyncio.shield(
                    self.llm.prefill_block(
                        chunk,
                        cache_view=cache_view,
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
        if logits is None:
            raise RuntimeError("Generation prefill returned no logits")
        else:
            return logits, time.perf_counter() - t0

    async def run_decode_attempt(
        self,
        decode_blocks: list[SharedCacheBlock],
        out_block: SharedCacheBlock,
        logits: object,
        force_tool_open: bool = False,
        effort_override: str | None = None,
        max_steps_override: int | None = None,
        temperature_override: float | None = None,
    ) -> tuple[Qwen4StreamParser, list[tuple[str, dict[str, object]]], int]:
        parser_effort = (
            effort_override
            if effort_override is not None
            else ("off" if force_tool_open else self.reasoning_effort)
        )
        max_steps = (
            max_steps_override
            if max_steps_override is not None
            else self.max_new_tokens
        )
        step_sampling = (
            SharedCacheSamplingParams(
                temperature=temperature_override,
                top_p=self.sampling_params.top_p,
                top_k=self.sampling_params.top_k,
            )
            if temperature_override is not None
            else self.sampling_params
        )
        parser = Qwen4StreamParser(
            self.control_ids,
            self.decode_ids,
            self.parse_tool_tokens,
            reasoning_effort=parser_effort,
        )
        raw_calls: list[tuple[str, dict[str, object]]] = []
        if force_tool_open:
            tok = self.control_ids.tool_open
        else:
            tok = int(
                await self.llm.sample(
                    logits,
                    temperature=step_sampling.temperature,
                    top_p=step_sampling.top_p,
                    top_k=step_sampling.top_k,
                )
            )
        steps = 0
        ctx = SharedCacheContext(
            cache_view=SharedCacheView(decode_blocks), output_block=out_block
        )
        got_complete_tool = False
        forced_think_close = False
        while steps < max_steps and tok not in self.stop_token_ids:
            steps += 1
            self.stats["tokens_decoded"] += 1
            if (
                parser.in_think
                and not forced_think_close
                and parser.reasoning_token_count >= self.max_think_tokens
            ):
                forced_think_close = True
                logger.info(
                    f"[Qwen4ThinkCap] forcing </think> at {parser.reasoning_token_count} tokens"
                )
                tok = self.control_ids.think_close
            elif parser.in_tool and (
                tok == self.control_ids.tool_open or len(parser.buf) > 84
            ):
                if (
                    tok == self.control_ids.tool_open
                    and not parser.buf
                    and self.newline_token_id is not None
                ):
                    self.stats["duplicate_tool_open_escaped"] += 1
                    logger.info(
                        "[Qwen4Esc] escaped duplicate <tool_call> at empty body -> newline"
                    )
                    tok = self.newline_token_id
                else:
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
            if parser.in_tool and len(parser.buf) >= 10:
                tail = parser.buf
                hit_tok_rep = len(tail) >= 12 and any(
                    tail[-k:] == tail[-2 * k : -k] == tail[-3 * k : -2 * k]
                    for k in (1, 2, 3)
                )
                body_head = self.decode_ids(list(parser.buf)).lstrip()
                no_function = not body_head.startswith("<function")
                tag_runaway = (
                    body_head.startswith("<function=")
                    and ">" not in body_head
                    and len(body_head) > 34
                )
                if no_function or tag_runaway or hit_tok_rep:
                    self.stats["monologue_early_cuts"] += 1
                    parser.monologue_cut = True
                    break
                elif "\\n\\n\\n" in body_head or "\n\n\n" in body_head:
                    self.stats["monologue_early_cuts"] += 1
                    parser.monologue_cut = True
                    break
                else:
                    pass
                if ">" in body_head and body_head.startswith("<function="):
                    gt_idx = body_head.find(">")
                    fn_raw = body_head[len("<function=") : gt_idx].strip()
                    p_raw = self.tool_schemas.get(fn_raw, {}).get("properties")
                    max_params = len(p_raw) if isinstance(p_raw, Mapping) else 8
                    if body_head.count("<parameter=") > max_params:
                        self.stats["monologue_early_cuts"] += 1
                        parser.monologue_cut = True
                        break
                    else:
                        pass
                else:
                    pass
            else:
                pass
            if not parser.in_tool and parser.tool_calls_emitted == 0:
                spoken_so_far = "".join(parser.text_parts)
                stripped_low = spoken_so_far.lstrip().lower()
                mono_min_len = 220 if parser_effort != "off" else 56
                max_spoken_len = 360 if parser_effort != "off" else 220
                hit_mono_prefix = len(spoken_so_far) >= mono_min_len and (
                    stripped_low.startswith(MONOLOGUE_PREFIXES)
                )
                if len(spoken_so_far) > max_spoken_len or hit_mono_prefix:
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
                            sampling_params=step_sampling,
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

    async def run_decode_attempt_mtp(
        self,
        decode_blocks: list[SharedCacheBlock],
        out_block: SharedCacheBlock,
        first_tok: int,
        effort_override: str | None = None,
        max_steps_override: int | None = None,
    ) -> tuple[Qwen4StreamParser, list[tuple[str, dict[str, object]]], int]:
        mtp = self.mtp_runner
        if mtp is None:
            raise RuntimeError("run_decode_attempt_mtp called without mtp_runner")
        else:
            pass
        parser_effort = (
            effort_override if effort_override is not None else self.reasoning_effort
        )
        max_steps = (
            max_steps_override
            if max_steps_override is not None
            else self.max_new_tokens
        )
        parser = Qwen4StreamParser(
            self.control_ids,
            self.decode_ids,
            self.parse_tool_tokens,
            reasoning_effort=parser_effort,
        )
        ctx = SharedCacheContext(
            cache_view=SharedCacheView(decode_blocks), output_block=out_block
        )
        raw_calls: list[tuple[str, dict[str, object]]] = []
        steps = 0
        mtp_steps = 0
        acc_draft = 0
        cur_tok = int(first_tok)
        got_complete_tool = False
        forced_think_close = False
        stop_early = False

        while steps < max_steps and not stop_early:
            if cur_tok in self.stop_token_ids:
                break
            else:
                pass
            acc_seq, next_tok, st = mtp.mtp_step(ctx, cur_tok)
            mtp_steps += 1
            raw_acc = st.get("accepted_draft", 0)
            if isinstance(raw_acc, int):
                acc_draft += raw_acc
            else:
                pass
            for tok in acc_seq:
                if steps >= max_steps:
                    stop_early = True
                    break
                elif tok in self.stop_token_ids:
                    stop_early = True
                    break
                else:
                    pass
                steps += 1
                self.stats["tokens_decoded"] += 1
                if (
                    parser.in_think
                    and not forced_think_close
                    and parser.reasoning_token_count >= self.max_think_tokens
                ):
                    forced_think_close = True
                    logger.info(
                        f"[Qwen4ThinkCap] forcing </think> at {parser.reasoning_token_count} tokens"
                    )
                    parser.feed(self.control_ids.think_close)
                    next_tok = self.control_ids.think_close
                    break
                elif parser.in_tool and (
                    tok == self.control_ids.tool_open or len(parser.buf) > 84
                ):
                    if (
                        tok == self.control_ids.tool_open
                        and not parser.buf
                        and self.newline_token_id is not None
                    ):
                        self.stats["duplicate_tool_open_escaped"] += 1
                        logger.info(
                            "[Qwen4Esc] escaped duplicate <tool_call> at empty body -> newline"
                        )
                        parser.feed(self.newline_token_id)
                        next_tok = self.newline_token_id
                        break
                    else:
                        self.stats["monologue_early_cuts"] += 1
                        parser.monologue_cut = True
                        stop_early = True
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
                    stop_early = True
                    break
                else:
                    pass
                if parser.in_tool and len(parser.buf) >= 10:
                    tail = parser.buf
                    hit_tok_rep = len(tail) >= 12 and any(
                        tail[-k:] == tail[-2 * k : -k] == tail[-3 * k : -2 * k]
                        for k in (1, 2, 3)
                    )
                    body_head = self.decode_ids(list(parser.buf)).lstrip()
                    no_function = not body_head.startswith("<function")
                    tag_runaway = (
                        body_head.startswith("<function=")
                        and ">" not in body_head
                        and len(body_head) > 34
                    )
                    if (
                        no_function
                        or tag_runaway
                        or hit_tok_rep
                        or "\\n\\n\\n" in body_head
                        or "\n\n\n" in body_head
                    ):
                        self.stats["monologue_early_cuts"] += 1
                        parser.monologue_cut = True
                        stop_early = True
                        break
                    else:
                        pass
                else:
                    pass
                if not parser.in_tool and parser.tool_calls_emitted == 0:
                    spoken_so_far = "".join(parser.text_parts)
                    stripped_low = spoken_so_far.lstrip().lower()
                    mono_min_len = 220 if parser_effort != "off" else 56
                    max_spoken_len = 360 if parser_effort != "off" else 220
                    hit_mono_prefix = len(spoken_so_far) >= mono_min_len and (
                        stripped_low.startswith(MONOLOGUE_PREFIXES)
                    )
                    if len(spoken_so_far) > max_spoken_len or hit_mono_prefix:
                        self.stats["monologue_early_cuts"] += 1
                        parser.monologue_cut = True
                        stop_early = True
                        break
                    else:
                        pass
                else:
                    pass
            cur_tok = int(next_tok)
        for seg in parser.finish():
            if isinstance(seg, ToolCallSegment) and not got_complete_tool:
                decoded_args = json.loads(seg.arguments_json)
                if isinstance(decoded_args, dict):
                    raw_calls.append((seg.name, decoded_args))
                else:
                    pass
            else:
                pass
        if mtp_steps > 0:
            mean_acc = (mtp_steps + acc_draft) / mtp_steps
            logger.info(
                f"[Qwen4MTP] steps={steps} mtp_steps={mtp_steps} "
                f"accepted_draft={acc_draft} mean_acc={mean_acc:.2f}"
            )
        else:
            pass
        return parser, raw_calls, steps
