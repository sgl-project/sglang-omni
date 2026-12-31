# SPDX-License-Identifier: Apache-2.0
"""Control-token-aware streaming parser for Qwen4 tool calls and speech text.

Pure Python module (no torch dependency). Qwen4 control markers such as tool_call
and think tags are single dedicated token IDs, so tracking them by token ID never
splits inside BPE pieces and never leaks thinking text into TTS or tool drafts.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sglang_omni.agent.session import ItemKind, SessionState
from sglang_omni.agent.tool_parser import StreamSegment, TextSegment, ToolCallSegment

REPLACEMENT_CHAR = "\ufffd"
VALID_ROLES = frozenset({"user", "assistant", "system", "tool"})


def normalize_chat_tools(tools: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Normalize OpenAI Realtime flat tool specs into chat tools format."""
    out: list[dict[str, object]] = []
    for entry in tools:
        existing_fn = entry.get("function")
        if isinstance(existing_fn, dict):
            out.append({"type": "function", "function": dict(existing_fn)})
        else:
            name = entry.get("name")
            if isinstance(name, str) and name:
                params = entry.get("parameters")
                parameters = (
                    dict(params)
                    if isinstance(params, dict)
                    else {"type": "object", "properties": {}}
                )
                out.append(
                    {
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": entry.get("description") or "",
                            "parameters": parameters,
                        },
                    }
                )
            else:
                pass
    return out


def build_qwen4_messages(
    state: SessionState,
    fallback_instructions: str = "",
    system_addendum: str = "",
) -> list[dict[str, object]]:
    """Build canonical Qwen4 chat messages from live SessionStore items.

    Groups each assistant turn's text and tool_calls into one assistant message
    immediately followed by matching tool outputs in call order, so insertion
    timing between output_item.done and response completion never separates a
    tool message from its assistant tool_calls message. Reads outputs from live
    items so client fold replacements automatically take effect.
    """
    instructions = state.instructions or fallback_instructions
    if instructions and system_addendum:
        sys_content = instructions.rstrip() + "\n\n" + system_addendum.strip()
    else:
        sys_content = instructions or system_addendum

    messages: list[dict[str, object]] = []
    if sys_content:
        messages.append({"role": "system", "content": sys_content})
    else:
        pass

    output_by_call_id: dict[str, str] = {}
    for rec in state.items:
        if rec.item_type == ItemKind.FUNCTION_CALL_OUTPUT and rec.call_id:
            output_by_call_id[rec.call_id] = (
                rec.text if rec.text else "(empty tool output)"
            )
        else:
            pass

    turn_texts: list[str] = []
    turn_calls: list[dict[str, object]] = []
    turn_call_ids: list[str] = []

    def flush_assistant_turn() -> None:
        if turn_texts or turn_calls:
            joined = "\n".join(t for t in turn_texts if t).strip()
            asst_msg: dict[str, object] = {
                "role": "assistant",
                "content": joined if joined else None,
                "reasoning_content": "",
            }
            if turn_calls:
                asst_msg["tool_calls"] = list(turn_calls)
            else:
                pass
            messages.append(asst_msg)
            for cid in turn_call_ids:
                if cid in output_by_call_id:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": output_by_call_id.pop(cid),
                        }
                    )
                else:
                    pass
            turn_texts.clear()
            turn_calls.clear()
            turn_call_ids.clear()
        else:
            pass

    for item in state.items:
        if item.item_type == ItemKind.FUNCTION_CALL:
            call_id = item.call_id or item.item_id
            turn_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": item.tool_name or "",
                        "arguments": item.arguments_json or "{}",
                    },
                }
            )
            turn_call_ids.append(call_id)
        elif item.item_type == ItemKind.FUNCTION_CALL_OUTPUT:
            pass
        elif item.item_type == ItemKind.MESSAGE:
            role = item.role if item.role in VALID_ROLES else "user"
            if role == "assistant":
                if item.text:
                    turn_texts.append(item.text)
                else:
                    pass
            elif role == "tool":
                pass
            else:
                flush_assistant_turn()
                if item.text:
                    messages.append({"role": role, "content": item.text})
                else:
                    pass
        else:
            pass
    flush_assistant_turn()
    return messages


@dataclass(frozen=True, kw_only=True)
class StreamTokenIds:
    think_open: int
    think_close: int
    tool_open: int
    tool_close: int
    im_end: int
    endoftext: int


@dataclass(frozen=True, kw_only=True)
class ToolParseResult:
    name: str
    arguments: dict[str, object]


class TokenTextDecoder(Protocol):
    def __call__(self, token_ids: Sequence[int]) -> str: ...


class ToolTokenParser(Protocol):
    def __call__(self, token_ids: Sequence[int]) -> list[ToolParseResult]: ...


class Qwen4StreamParser:
    """Converts generated token IDs into TextSegment and ToolCallSegment items."""

    def __init__(
        self,
        ids: StreamTokenIds,
        decode_tokens: TokenTextDecoder,
        parse_tools: ToolTokenParser,
        reasoning_effort: str = "low",
    ) -> None:
        self.ids = ids
        self.decode_tokens = decode_tokens
        self.parse_tools = parse_tools
        self.in_think = reasoning_effort != "off"
        self.in_tool = False
        self.buf: list[int] = []
        self.emitted_chars = 0
        self.done = False
        self.finished_once = False
        self.tool_calls_emitted = 0
        self.invalid_drafts: list[str] = []
        self.text_parts: list[str] = []
        self.reasoning_token_count = 0

    def feed(self, token_id: int) -> list[StreamSegment]:
        if self.done:
            return []
        else:
            pass

        if token_id == self.ids.im_end or token_id == self.ids.endoftext:
            self.done = True
            return self.finish()
        elif self.in_think:
            if token_id == self.ids.think_close:
                self.in_think = False
            else:
                self.reasoning_token_count += 1
            return []
        elif self.in_tool:
            if token_id == self.ids.tool_close:
                segments = self.close_tool()
                self.in_tool = False
                self.buf = []
                return segments
            else:
                self.buf.append(token_id)
                return []
        else:
            if token_id == self.ids.tool_open:
                segments = self.flush_text()
                self.in_tool = True
                self.buf = []
                return segments
            else:
                self.buf.append(token_id)
                return self.emit_safe_delta()

    def emit_safe_delta(self) -> list[StreamSegment]:
        if not self.buf:
            return []
        else:
            pass
        text = self.decode_tokens(self.buf)
        usable = text.rstrip(REPLACEMENT_CHAR)
        if len(usable) > self.emitted_chars:
            delta = usable[self.emitted_chars :]
            self.emitted_chars = len(usable)
            if delta:
                self.text_parts.append(delta)
                return [TextSegment(text=delta)]
            else:
                return []
        else:
            return []

    def flush_text(self) -> list[StreamSegment]:
        if not self.buf:
            return []
        else:
            pass
        text = self.decode_tokens(self.buf)
        remaining = text[self.emitted_chars :].rstrip(REPLACEMENT_CHAR)
        self.buf = []
        self.emitted_chars = 0
        if remaining:
            self.text_parts.append(remaining)
            return [TextSegment(text=remaining)]
        else:
            return []

    def close_tool(self) -> list[StreamSegment]:
        try:
            results = self.parse_tools(list(self.buf))
        except (ValueError, KeyError, TypeError) as exc:
            self.invalid_drafts.append(f"tool_parse_error:{exc}"[:240])
            return []
        if not results:
            self.invalid_drafts.append("tool_parse_empty")
            return []
        else:
            pass
        segments: list[StreamSegment] = []
        for item in results:
            if not item.name:
                self.invalid_drafts.append("tool_empty_name")
            else:
                arguments_json = json.dumps(item.arguments, ensure_ascii=False)
                segments.append(
                    ToolCallSegment(name=item.name, arguments_json=arguments_json)
                )
                self.tool_calls_emitted += 1
        return segments

    def finish(self) -> list[StreamSegment]:
        if self.finished_once:
            return []
        else:
            pass
        self.finished_once = True
        self.done = True
        if self.in_tool:
            self.invalid_drafts.append(
                "unclosed_tool_body:" + self.decode_tokens(self.buf)[:160]
            )
            self.in_tool = False
            self.buf = []
            return []
        elif self.in_think:
            self.in_think = False
            self.buf = []
            return []
        else:
            return self.flush_text()
