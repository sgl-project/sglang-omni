# SPDX-License-Identifier: Apache-2.0
"""Reply text decoding and structured tool calls."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.frame_payloads import ToolCallPayload

FUNCTION_ENVELOPE_PATTERN = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PARAMETER_PATTERN = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.S)
IDENTIFIER_PATTERN = re.compile(r"[^\s<>]+")


@dataclass(frozen=True, kw_only=True)
class ParsedToolCall:
    """Validated AmphionLive XML-style tool call."""

    name: str
    arguments: dict[str, str]
    text: str
    delegate_mode: str | None = None

    def to_payload_dict(self) -> ToolCallPayload:
        payload: ToolCallPayload = {
            "name": self.name,
            "arguments": dict(self.arguments),
            "text": self.text,
        }
        if self.delegate_mode is not None:
            payload["delegate_mode"] = self.delegate_mode
        else:
            pass
        return payload


def checked_tool_call(
    call_text: str, *, delegate_mode: str | None = None
) -> ParsedToolCall:
    """Validate a complete tool_call envelope and return a structured ParsedToolCall."""
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    if not call_text.startswith(open_tag) or not call_text.endswith(close_tag):
        raise ValueError("Invalid generated tool call: incomplete envelope")
    else:
        pass
    envelope_body = call_text[len(open_tag) : -len(close_tag)].strip()
    match = FUNCTION_ENVELOPE_PATTERN.fullmatch(envelope_body)
    if match is None or IDENTIFIER_PATTERN.fullmatch(match.group(1).strip()) is None:
        raise ValueError("Invalid generated tool call: malformed function")
    else:
        pass
    arguments: dict[str, str] = {}
    previous_end = 0
    parameter_payload = match.group(2)
    for parameter_match in PARAMETER_PATTERN.finditer(parameter_payload):
        if parameter_payload[previous_end : parameter_match.start()].strip():
            raise ValueError("Invalid generated tool call: malformed parameters")
        else:
            pass
        parameter_name = parameter_match.group(1).strip()
        parameter_value = parameter_match.group(2)
        if (
            IDENTIFIER_PATTERN.fullmatch(parameter_name) is None
            or parameter_name in arguments
        ):
            raise ValueError(
                "Invalid generated tool call: malformed or duplicate parameter"
            )
        else:
            pass
        arguments[parameter_name] = parameter_value
        previous_end = parameter_match.end()
    if parameter_payload[previous_end:].strip():
        raise ValueError("Invalid generated tool call: malformed parameters")
    else:
        pass
    function_name = match.group(1).strip()
    resolved_delegate_mode = delegate_mode if function_name == "delegate" else None
    return ParsedToolCall(
        name=function_name,
        arguments=arguments,
        text=call_text,
        delegate_mode=resolved_delegate_mode,
    )


def decode_tokens_text(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: list[int],
    *,
    keep_special: bool = False,
) -> str:
    """Decode Thinker token IDs using the checkpoint tokenizer."""
    if not token_ids:
        return ""
    else:
        return tokenizer.decode(token_ids, skip_special_tokens=not keep_special)


@dataclass(kw_only=True)
class ActiveReplyState:
    """State of the assistant reply currently open in Stage 1 Thinker."""

    reply_id: int
    start_frame: int
    token_ids: list[int] = field(default_factory=list)
    text_finished: bool = False
    sent_character_count: int = 0
    speech_pending: bool = True


def advance_reply_text(
    tokenizer: PreTrainedTokenizerBase, reply: ActiveReplyState
) -> tuple[str, str]:
    """Incrementally decode reply tokens without splitting multi-byte UTF-8 characters."""
    full_text = decode_tokens_text(tokenizer, reply.token_ids, keep_special=False)
    if len(full_text) > reply.sent_character_count and not full_text.endswith("\ufffd"):
        delta = full_text[reply.sent_character_count :]
        reply.sent_character_count = len(full_text)
        return delta, full_text
    else:
        return "", full_text
