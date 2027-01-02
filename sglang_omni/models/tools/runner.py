# SPDX-License-Identifier: Apache-2.0
"""Execute configured Python functions for tool calls."""

import asyncio
import inspect
import logging
import math
from collections.abc import Callable, Mapping

from pydantic import JsonValue

from sglang_omni.proto.tools import ToolCall, ToolResponse
from sglang_omni.utils.imports import import_string

logger = logging.getLogger(__name__)

ToolFunction = Callable[[Mapping[str, object]], object]
MAX_TOOL_RESPONSE_DEPTH = 64
MSGPACK_MIN_INTEGER = -(2**63)
MSGPACK_MAX_INTEGER = 2**64 - 1


def tool_response_data(value: object, depth: int = 0) -> JsonValue:
    """Copy finite JSON data into the range shared by the tool wire and formatter."""
    if depth > MAX_TOOL_RESPONSE_DEPTH:
        raise ValueError("tool response exceeds maximum nesting depth")
    elif value is None or isinstance(value, bool):
        return value
    elif isinstance(value, str):
        return value.encode("utf-8").decode("utf-8")
    elif isinstance(value, int):
        integer = int(value)
        if MSGPACK_MIN_INTEGER <= integer <= MSGPACK_MAX_INTEGER:
            return integer
        else:
            raise ValueError("tool response integer exceeds MessagePack range")
    elif isinstance(value, float):
        number = float(value)
        if math.isfinite(number):
            return number
        else:
            raise ValueError("tool response number must be finite")
    elif isinstance(value, (list, tuple)):
        return [tool_response_data(element, depth + 1) for element in value]
    elif isinstance(value, dict):
        response: dict[str, JsonValue] = {}
        for name, element in dict.items(value):
            if isinstance(name, str):
                response[name.encode("utf-8").decode("utf-8")] = tool_response_data(
                    element, depth + 1
                )
            else:
                raise ValueError("tool response object keys must be strings")
        return response
    else:
        raise ValueError("tool response must contain JSON data")


class ToolRunner:
    """Answer tool calls with JSON data, containing tool and result errors per call."""

    def __init__(self, tools: dict[str, ToolFunction]) -> None:
        self.tools = tools

    @classmethod
    def from_paths(cls, tools: dict[str, str]) -> "ToolRunner":
        return cls({name: import_string(path) for name, path in tools.items()})

    async def respond(self, call: ToolCall) -> ToolResponse:
        tool = self.tools.get(call.name)
        if tool is None:
            response: object = {"error": f"unknown tool {call.name}"}
        elif not isinstance(call.arguments, dict):
            response = {"error": "arguments must be an object"}
        else:
            try:
                if inspect.iscoroutinefunction(tool):
                    response = await tool(call.arguments)
                else:
                    response = await asyncio.to_thread(tool, call.arguments)
                response = tool_response_data(response)
            except Exception:
                logger.warning(f"tool {call.name} failed")
                response = {"error": "tool failed"}
        return ToolResponse(id=call.id, name=call.name, response=response)

    async def respond_all(self, calls: list[ToolCall]) -> list[ToolResponse]:
        return [await self.respond(call) for call in calls]
