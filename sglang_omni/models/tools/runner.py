# SPDX-License-Identifier: Apache-2.0
"""Execute configured Python functions for tool calls."""

import asyncio
import inspect
import json
import logging
import math
from collections.abc import Mapping
from typing import Protocol

import msgpack

from sglang_omni.proto.session import DEFAULT_MAX_CHUNK_BYTES
from sglang_omni.proto.tools import ToolCall, ToolResponse
from sglang_omni.utils.imports import import_string
from sglang_omni.utils.json import JsonValue

logger = logging.getLogger(__name__)

MSGPACK_MIN_INT = -(1 << 63)
MSGPACK_MAX_INT = (1 << 64) - 1
MAX_TOOL_RESPONSE_DEPTH = 64
MAX_TOOL_RESPONSE_BYTES = DEFAULT_MAX_CHUNK_BYTES
TOOL_EXECUTION_ERROR = "tool execution failed"
INVALID_TOOL_RESPONSE_ERROR = "tool returned an invalid response"


class ToolFunction(Protocol):
    """Callable Python tool receiving an argument mapping."""

    def __call__(self, arguments: Mapping[str, object]) -> object: ...


def normalize_tool_response(
    raw_response: object,
    *,
    max_depth: int = MAX_TOOL_RESPONSE_DEPTH,
    max_bytes: int = MAX_TOOL_RESPONSE_BYTES,
) -> tuple[JsonValue, int]:
    """Validate and normalize one tool result into finite JSON safe for MessagePack and JSON."""
    if max_depth < 1:
        raise ValueError("max_depth must be positive")
    else:
        pass
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    else:
        pass

    active_container_ids: set[int] = set()
    estimated_bytes = 0

    def add_bytes(byte_count: int) -> None:
        nonlocal estimated_bytes
        estimated_bytes += byte_count
        if estimated_bytes > max_bytes:
            raise ValueError("tool response exceeds maximum size")
        else:
            pass

    def normalize_string(text: str) -> str:
        encoded_bytes = str.encode(text, "utf-8")
        add_bytes(len(encoded_bytes) + 2)
        if type(text) is str:
            return text
        else:
            return encoded_bytes.decode("utf-8")

    def normalize_node(current_value: object, nesting_depth: int) -> JsonValue:
        if current_value is None:
            add_bytes(4)
            return None
        elif isinstance(current_value, bool):
            add_bytes(4 if current_value else 5)
            return current_value
        elif isinstance(current_value, int):
            normalized_int = (
                current_value if type(current_value) is int else int(current_value)
            )
            if normalized_int < MSGPACK_MIN_INT or normalized_int > MSGPACK_MAX_INT:
                raise ValueError("tool response integer out of wire range")
            else:
                pass
            add_bytes(len(str(normalized_int)))
            return normalized_int
        elif isinstance(current_value, float):
            normalized_float = (
                current_value if type(current_value) is float else float(current_value)
            )
            if not math.isfinite(normalized_float):
                raise ValueError("tool response float must be finite")
            else:
                pass
            add_bytes(len(repr(normalized_float)))
            return normalized_float
        elif isinstance(current_value, str):
            return normalize_string(current_value)
        elif isinstance(current_value, (list, tuple)):
            if nesting_depth >= max_depth:
                raise ValueError("tool response exceeds maximum nesting depth")
            else:
                pass
            container_id = id(current_value)
            if container_id in active_container_ids:
                raise ValueError("tool response contains a cycle")
            else:
                pass
            add_bytes(2)
            active_container_ids.add(container_id)
            try:
                normalized_items: list[JsonValue] = []
                for element_index, element in enumerate(current_value):
                    if element_index > 0:
                        add_bytes(1)
                    else:
                        pass
                    normalized_items.append(normalize_node(element, nesting_depth + 1))
                return normalized_items
            finally:
                active_container_ids.remove(container_id)
        elif isinstance(current_value, dict):
            if nesting_depth >= max_depth:
                raise ValueError("tool response exceeds maximum nesting depth")
            else:
                pass
            container_id = id(current_value)
            if container_id in active_container_ids:
                raise ValueError("tool response contains a cycle")
            else:
                pass
            add_bytes(2)
            active_container_ids.add(container_id)
            try:
                normalized_mapping: dict[str, JsonValue] = {}
                for entry_index, (entry_key, entry_value) in enumerate(
                    current_value.items()
                ):
                    if not isinstance(entry_key, str):
                        raise ValueError("tool response mapping keys must be strings")
                    else:
                        pass
                    if entry_index > 0:
                        add_bytes(1)
                    else:
                        pass
                    normalized_key = normalize_string(entry_key)
                    if normalized_key in normalized_mapping:
                        raise ValueError("tool response mapping has duplicate keys")
                    else:
                        pass
                    add_bytes(1)
                    normalized_mapping[normalized_key] = normalize_node(
                        entry_value, nesting_depth + 1
                    )
                return normalized_mapping
            finally:
                active_container_ids.remove(container_id)
        else:
            raise ValueError("tool response contains an unsupported type")

    normalized_value = normalize_node(raw_response, 0)
    encoded_json_bytes = len(
        json.dumps(normalized_value, allow_nan=False).encode("utf-8")
    )
    encoded_wire_bytes = len(msgpack.packb(normalized_value, use_bin_type=True))
    serialized_bytes = max(encoded_json_bytes, encoded_wire_bytes)
    if serialized_bytes > max_bytes:
        raise ValueError("tool response exceeds maximum serialized size")
    else:
        pass
    return normalized_value, serialized_bytes


class ToolRunner:
    """Answers each tool call; an unknown tool, non-object arguments, a tool exception, or an invalid result becomes a safe error response so the model answers it instead of failing the Session."""

    def __init__(
        self,
        tools: dict[str, ToolFunction],
        *,
        max_response_depth: int = MAX_TOOL_RESPONSE_DEPTH,
        max_response_bytes: int = MAX_TOOL_RESPONSE_BYTES,
    ) -> None:
        self.tools = tools
        self.max_response_depth = max_response_depth
        self.max_response_bytes = max_response_bytes

    @classmethod
    def from_paths(cls, tools: dict[str, str]) -> "ToolRunner":
        return cls({name: import_string(path) for name, path in tools.items()})

    async def respond_with_size(
        self,
        call: ToolCall,
        *,
        max_response_bytes: int | None = None,
    ) -> tuple[ToolResponse, int]:
        byte_budget = (
            self.max_response_bytes
            if max_response_bytes is None
            else max_response_bytes
        )
        tool = self.tools.get(call.name)
        if tool is None:
            response: JsonValue = {"error": f"unknown tool {call.name}"}
            used_bytes = 0
        elif not isinstance(call.arguments, dict):
            response = {"error": "arguments must be an object"}
            used_bytes = 0
        else:
            try:
                if inspect.iscoroutinefunction(tool):
                    raw_response = await tool(call.arguments)
                else:
                    raw_response = await asyncio.to_thread(tool, call.arguments)
            except Exception as error:
                logger.warning(f"tool {call.name} failed with {type(error).__name__}")
                response = {"error": TOOL_EXECUTION_ERROR}
                used_bytes = 0
            else:
                try:
                    response, used_bytes = normalize_tool_response(
                        raw_response,
                        max_depth=self.max_response_depth,
                        max_bytes=byte_budget,
                    )
                except Exception as error:
                    error_type = type(error).__name__
                    logger.warning(
                        f"tool {call.name} returned an invalid response ({error_type})"
                    )
                    response = {"error": INVALID_TOOL_RESPONSE_ERROR}
                    used_bytes = 0
        return ToolResponse(id=call.id, name=call.name, response=response), used_bytes

    async def respond(self, call: ToolCall) -> ToolResponse:
        answered, _ = await self.respond_with_size(call)
        return answered

    async def respond_all(self, calls: list[ToolCall]) -> list[ToolResponse]:
        responses: list[ToolResponse] = []
        remaining_bytes = self.max_response_bytes
        for call in calls:
            answered, used_bytes = await self.respond_with_size(
                call, max_response_bytes=remaining_bytes
            )
            responses.append(answered)
            remaining_bytes = max(0, remaining_bytes - used_bytes)
        return responses
