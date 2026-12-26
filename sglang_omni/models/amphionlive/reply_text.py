# SPDX-License-Identifier: Apache-2.0
"""Reply text decoding and structured tool calls."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.frame_payloads import ToolCallPayload

FUNCTION_OPEN_PREFIX = "<function="
FUNCTION_CLOSE_TAG = "</function>"
PARAMETER_OPEN_PREFIX = "<parameter="
PARAMETER_CLOSE_TAG = "</parameter>"
IDENTIFIER_PATTERN = re.compile(r"[^\s<>]+")


@dataclass(frozen=True, kw_only=True)
class ParsedToolCall:
    """Validated AmphionLive XML-style tool call."""

    name: str
    arguments: dict[str, str]

    def to_payload_dict(self) -> ToolCallPayload:
        return {"name": self.name, "arguments": dict(self.arguments)}


def checked_tool_call(call_text: str) -> ParsedToolCall:
    """Validate a complete tool_call envelope and return a structured ParsedToolCall."""
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    if not call_text.startswith(open_tag) or not call_text.endswith(close_tag):
        raise ValueError("Invalid generated tool call: incomplete envelope")
    else:
        pass
    envelope_body = call_text[len(open_tag) : -len(close_tag)].strip()
    if not envelope_body.startswith(FUNCTION_OPEN_PREFIX) or not envelope_body.endswith(
        FUNCTION_CLOSE_TAG
    ):
        raise ValueError("Invalid generated tool call: malformed function")
    else:
        pass
    function_name_start = len(FUNCTION_OPEN_PREFIX)
    function_name_end = envelope_body.find(">", function_name_start)
    body_end = len(envelope_body) - len(FUNCTION_CLOSE_TAG)
    if function_name_end == -1 or function_name_end > body_end:
        raise ValueError("Invalid generated tool call: malformed function")
    else:
        pass
    function_name = envelope_body[function_name_start:function_name_end].strip()
    if IDENTIFIER_PATTERN.fullmatch(function_name) is None:
        raise ValueError("Invalid generated tool call: malformed function")
    else:
        pass
    arguments: dict[str, str] = {}
    parameter_payload = envelope_body[function_name_end + 1 : body_end]
    cursor = 0
    payload_length = len(parameter_payload)
    while cursor < payload_length:
        while cursor < payload_length and parameter_payload[cursor].isspace():
            cursor += 1
        if cursor >= payload_length:
            break
        else:
            pass
        if not parameter_payload.startswith(PARAMETER_OPEN_PREFIX, cursor):
            raise ValueError("Invalid generated tool call: malformed parameters")
        else:
            pass
        parameter_name_start = cursor + len(PARAMETER_OPEN_PREFIX)
        parameter_name_end = parameter_payload.find(">", parameter_name_start)
        if parameter_name_end == -1 or parameter_name_end == parameter_name_start:
            raise ValueError("Invalid generated tool call: malformed parameters")
        else:
            pass
        close_tag_start = parameter_payload.find(
            PARAMETER_CLOSE_TAG, parameter_name_end + 1
        )
        if close_tag_start == -1:
            raise ValueError("Invalid generated tool call: malformed parameters")
        else:
            pass
        parameter_name = parameter_payload[
            parameter_name_start:parameter_name_end
        ].strip()
        parameter_value = parameter_payload[parameter_name_end + 1 : close_tag_start]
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
        cursor = close_tag_start + len(PARAMETER_CLOSE_TAG)
    return ParsedToolCall(name=function_name, arguments=arguments)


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
