# SPDX-License-Identifier: Apache-2.0
"""Incremental parser turning model text + tool_call tags into typed segments."""

from __future__ import annotations

import json
from dataclasses import dataclass

OPEN_TOOL_TAG = "<tool_call>"
CLOSE_TOOL_TAG = "</tool_call>"


@dataclass(frozen=True, kw_only=True)
class TextSegment:
    text: str


@dataclass(frozen=True, kw_only=True)
class ToolCallSegment:
    name: str
    arguments_json: str


StreamSegment = TextSegment | ToolCallSegment


def held_suffix_length(buffer: str, tag: str) -> int:
    """Length of trailing text that could still become an opening tag."""

    max_length = min(len(buffer), len(tag) - 1)
    for length in range(max_length, 0, -1):
        if tag.startswith(buffer[-length:]):
            return length
        else:
            pass
    return 0


def decode_tool_payload(raw_json: str) -> tuple[str, str] | None:
    try:
        decoded = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, dict):
        return None
    else:
        pass
    name = decoded.get("name")
    arguments = decoded.get("arguments", decoded.get("parameters"))
    if not isinstance(name, str) or not name:
        return None
    elif arguments is None:
        return name, "{}"
    elif isinstance(arguments, dict):
        return name, json.dumps(arguments, ensure_ascii=False)
    else:
        return None


class IncrementalToolCallParser:
    """Holds partial tags and unclosed tool bodies inside the server draft only."""

    def __init__(self) -> None:
        self.buffer = ""
        self.in_tool = False
        self.invalid_drafts: list[str] = []

    def feed(self, text_delta: str) -> list[StreamSegment]:
        self.buffer += text_delta
        segments: list[StreamSegment] = []
        while self.buffer:
            if self.in_tool:
                close_index = self.buffer.find(CLOSE_TOOL_TAG)
                if close_index < 0:
                    break
                else:
                    pass
                raw_payload = self.buffer[:close_index]
                self.buffer = self.buffer[close_index + len(CLOSE_TOOL_TAG) :]
                self.in_tool = False
                parsed = decode_tool_payload(raw_payload)
                if parsed is None:
                    self.invalid_drafts.append(raw_payload[:200])
                else:
                    name, arguments_json = parsed
                    segments.append(
                        ToolCallSegment(name=name, arguments_json=arguments_json)
                    )
            else:
                open_index = self.buffer.find(OPEN_TOOL_TAG)
                if open_index >= 0:
                    plain = self.buffer[:open_index]
                    if plain:
                        segments.append(TextSegment(text=plain))
                    else:
                        pass
                    self.buffer = self.buffer[open_index + len(OPEN_TOOL_TAG) :]
                    self.in_tool = True
                else:
                    held = held_suffix_length(self.buffer, OPEN_TOOL_TAG)
                    emit_length = len(self.buffer) - held
                    if emit_length > 0:
                        segments.append(TextSegment(text=self.buffer[:emit_length]))
                        self.buffer = self.buffer[emit_length:]
                    else:
                        pass
                    break
        return segments

    def finish(self) -> list[StreamSegment]:
        segments: list[StreamSegment] = []
        if self.in_tool:
            self.invalid_drafts.append(self.buffer[:200])
            self.buffer = ""
            self.in_tool = False
        else:
            if self.buffer:
                segments.append(TextSegment(text=self.buffer))
            else:
                pass
            self.buffer = ""
        return segments
