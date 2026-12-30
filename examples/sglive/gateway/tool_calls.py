"""Chat Completions function calls shared by the router and the screen executor."""

from __future__ import annotations

import json
from typing import Literal, TypedDict

from pydantic import BaseModel, Field, JsonValue, TypeAdapter, field_validator

TAB_INDEX = TypeAdapter(int)


def action_choices(choices: list[dict[str, JsonValue]]) -> list[dict[str, JsonValue]]:
    """Only choice zero supplies actions, even when alternatives stream out of order."""
    return [
        choice
        for index, choice in enumerate(choices)
        if choice.get("index", index) == 0
    ]


class Parameters(TypedDict):
    type: Literal["object"]
    properties: dict[str, dict[str, str]]
    required: list[str]


class FunctionDefinition(TypedDict):
    name: str
    description: str
    parameters: Parameters


class ToolDefinition(TypedDict):
    type: Literal["function"]
    function: FunctionDefinition


def tool_parameters(tools: list[ToolDefinition]) -> dict[str, dict[str, str]]:
    """Read the required argument types from the definitions sent to the model."""
    functions = (entry["function"] for entry in tools)
    return {
        function["name"]: {
            key: spec["type"]
            for key, spec in function["parameters"]["properties"].items()
        }
        for function in functions
    }


def parse_tool_integer(
    function_name: str, parameter_name: str, value: str | int | float
) -> int:
    """Only pixel values may have a fractional part."""
    try:
        if parameter_name == "index":
            return TAB_INDEX.validate_python(value)
        else:
            return int(float(value))
    except (ValueError, OverflowError) as exc:
        raise ValueError(
            f"Invalid integer for {function_name}.{parameter_name}"
        ) from exc


def tool_action(name: str, arguments: dict[str, str | int]) -> dict[str, str | int]:
    if name == "answer":
        return {"action": "done", "answer": arguments.get("content", "")}
    elif name == "key" and str(arguments["key"]).strip().lower() in (
        "enter",
        "return",
        "numpadenter",
    ):
        return {"action": "enter"}
    else:
        return {"action": name, **arguments}


def validate_tool_call(
    name: str,
    arguments: object,
    parameters: dict[str, dict[str, str]],
) -> dict[str, str | int]:
    """Reject unknown tools and invalid arguments before dispatch."""
    if name not in parameters or not isinstance(arguments, dict):
        raise ValueError(f"Invalid function call for {name}")
    else:
        fields = parameters[name]
    if not fields:
        # Note (Jiaxin Deng): Qwen4-35B repeats the request in an argument of look, and the task ended with an error.
        arguments = {}
    elif name == "look":
        # The same model also adds arguments of its own to a tool that takes some, and may write a boolean.
        arguments = {
            key: str(value).strip().lower()
            for key, value in arguments.items()
            if key in fields
        }
    else:
        pass
    # Desktop clicks may omit the target description, open_app an empty rest, dictate an empty skip, and look its answer.
    required = fields.keys() - {"element", "rest", "skip", "look_back"}
    if not required <= arguments.keys() <= fields.keys():
        raise ValueError(f"Unexpected or missing arguments for {name}")
    else:
        validated: dict[str, str | int] = {}
        # History puts the optional desktop label after the coordinates, even though the schema lists it first.
        for key in sorted(fields, key=lambda field: field not in required):
            if key not in arguments:
                continue
            else:
                value = arguments[key]
            if fields[key] == "integer" and type(value) in (int, float, str):
                validated[key] = parse_tool_integer(name, key, value)
            elif fields[key] == "string" and isinstance(value, str):
                validated[key] = value
            else:
                raise ValueError(f"Invalid argument type for {name}.{key}")
    return tool_action(name, validated)


class FunctionCall(BaseModel):
    name: str = ""
    arguments: str = "{}"

    @field_validator("arguments", mode="before")
    @classmethod
    def encode_arguments(cls, value: str | dict[str, str | int | float]) -> str:
        """Some compatible servers return an object in a non-streamed response."""
        return json.dumps(value) if isinstance(value, dict) else value


class ToolCall(BaseModel):
    id: str = ""
    type: Literal["function"] = "function"
    function: FunctionCall

    def action(self, parameters: dict[str, dict[str, str]]) -> dict[str, str | int]:
        """Reject unknown tools and invalid arguments before dispatch."""
        return validate_tool_call(
            self.function.name, json.loads(self.function.arguments), parameters
        )


class ToolCallDelta(BaseModel):
    index: int = Field(ge=0, strict=True)
    id: str | None = None
    type: Literal["function"] | None = None
    function: dict[str, str | None] | None = None

    def merge_into(self, pending: dict[int, ToolCall]) -> None:
        if self.index in pending:
            call = pending[self.index]
        else:
            call = pending[self.index] = ToolCall(function=FunctionCall(arguments=""))
        if self.id and call.id and self.id != call.id:
            raise ValueError("Conflicting tool call IDs")
        else:
            call.id = self.id or call.id
        fragment = self.function or {}
        call.function.name += fragment.get("name") or ""
        call.function.arguments += fragment.get("arguments") or ""
