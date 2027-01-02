# SPDX-License-Identifier: Apache-2.0
"""VoiceChat tool-calling text protocol and the tool variant's declaration."""

import datetime
import threading
from collections.abc import ItemsView, Mapping
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.schema import PipelineConfig, StageConfig
from sglang_omni.models.nemotron_voicechat.duplex_config import (
    STAGES,
    TOOL_STAGE,
    VOICECHAT_NODE,
    NemotronVoiceChatDuplexPipelineConfig,
    NemotronVoiceChatToolPipelineConfig,
)
from sglang_omni.models.nemotron_voicechat.tools import (
    format_tool_response,
    parse_tool_calls,
    tool_system_prompt,
)
from sglang_omni.models.tools.runner import ToolRunner
from sglang_omni.models.tools.session import ToolHooks
from sglang_omni.pipeline.control_plane import deserialize_message, serialize_message
from sglang_omni.platforms import current_platform
from sglang_omni.proto.messages import StreamMessage
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.tools import ToolCall, tool_call_chunk, tool_response_chunk
from sglang_omni.scheduling.session import SessionContext
from sglang_omni.utils.imports import import_string

MODEL_NODES = tuple(STAGES) if current_platform.is_cpu() else (VOICECHAT_NODE,)


@pytest.mark.parametrize(
    ("call_text", "expected"),
    [
        (
            '<SPECIAL_20><TOOLCALL>[{"name": "a", "arguments": {"n": 1}}]</TOOLCALL><SPECIAL_21>',
            [{"name": "a", "arguments": {"n": 1}}],
        ),
        (
            '<SPECIAL_20>{"name": "a", "arguments": "{\\"n\\": 1}"}<SPECIAL_21>',
            [{"name": "a", "arguments": {"n": 1}}],
        ),
        ('<SPECIAL_20><TOOLCALL>[{"name": "a", "argu<SPECIAL_21>', []),
        ('<SPECIAL_20><TOOLCALL>[{"arguments": {}}]</TOOLCALL><SPECIAL_21>', []),
    ],
)
def test_parse_tool_calls(call_text: str, expected: list[dict[str, object]]) -> None:
    assert parse_tool_calls(call_text) == expected


def test_tool_prompt_and_response_text() -> None:
    prompt = tool_system_prompt(
        [
            {
                "function": {
                    "name": "lookup",
                    "description": "Look up a value.",
                    "parameters": {"type": "object"},
                }
            }
        ]
    )
    assert '<AVAILABLE_TOOLS>[{"description": "Look up a value."' in prompt
    assert prompt.endswith("or just respond to the user.")
    assert (
        format_tool_response(
            [
                {"id": "call_1_0", "name": "a", "response": {"x": 1}},
                {"id": "call_1_1", "name": "b", "response": {"y": 2}},
            ]
        )
        == '<TOOL_RESPONSE>[{"x": 1}, {"y": 2}]</TOOL_RESPONSE>'
    )


def test_tool_variant_stage_factories_and_tools_resolve() -> None:
    config = NemotronVoiceChatToolPipelineConfig(model_path="voicechat")
    for stage in config.stages:
        assert callable(import_string(stage.factory_path)), stage.name
    assert config.tools == {}
    assert config.stage_factory_kwargs(TOOL_STAGE)["tools"] == {}
    assert "tool_definitions" not in config.stage_named("thinker").factory.model_dump()
    assert config.session_graph().order() == (*MODEL_NODES, TOOL_STAGE)


def test_example_injects_tool_schema_and_function() -> None:
    example_path = (
        Path(__file__).resolve().parents[3] / "examples/nemotron_voicechat/tool.yaml"
    )
    config = ConfigManager.from_file(str(example_path)).config
    definitions = config.stage_factory_kwargs("thinker")["tool_definitions"]
    functions = config.stage_factory_kwargs(TOOL_STAGE)["tools"]
    assert [definition["function"]["name"] for definition in definitions] == list(
        functions
    )
    assert "generate_random_number" in tool_system_prompt(definitions)
    generate_random_number = import_string(functions["generate_random_number"])
    assert generate_random_number({"min": 40, "max": 40}) == {"result": 40}
    with pytest.raises(ValueError, match="min <= max"):
        generate_random_number({"min": 3, "max": 1})
    assert config.stage_named("thinker").factory.dtype == "bfloat16"
    assert config.session_graph().order() == (*MODEL_NODES, TOOL_STAGE)


def test_tool_registry_rejects_name_drift_and_unknown_selection():
    tool = {
        "function": {"name": "lookup", "parameters": {"type": "object"}},
        "implementation": "unused.module.lookup",
    }
    with pytest.raises(ValueError, match="function.name"):
        NemotronVoiceChatToolPipelineConfig(
            model_path="voicechat", tools={"other": tool}
        )
    with pytest.raises(ValueError, match="unknown tool"):
        NemotronVoiceChatToolPipelineConfig(
            model_path="voicechat", tools={"lookup": tool}, tool_names=["missing"]
        )
    config = NemotronVoiceChatToolPipelineConfig(
        model_path="voicechat", tools={"lookup": tool}, tool_names=[]
    )
    assert config.stage_factory_kwargs("thinker")["tool_definitions"] == []
    assert config.stage_factory_kwargs(TOOL_STAGE)["tools"] == {}


@pytest.mark.parametrize(
    "config_cls", [PipelineConfig, NemotronVoiceChatDuplexPipelineConfig]
)
def test_pipeline_without_tool_support_rejects_registry(config_cls):
    stages = [
        StageConfig(name="entry", process="entry", factory_path="unused", terminal=True)
    ]
    config = config_cls(model_path="unused", stages=stages)
    assert "tools" not in config.model_dump()
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        config_cls(model_path="unused", stages=stages, tools={})


class UnprintableResult:
    def __repr__(self) -> str:
        raise RuntimeError("private result representation")

    def __str__(self) -> str:
        raise RuntimeError("private result text")


class UnprintableToolError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("private exception text")


class DictionaryWithBrokenItems(dict[str, object]):
    def items(self) -> ItemsView[str, object]:
        raise RuntimeError("items override must not be used")


def wire_chunk(chunk: TimedChunk) -> TimedChunk:
    message = StreamMessage(
        request_id="tool-request",
        from_stage="tool",
        chunk=chunk.to_dict(),
        stage_name="tool",
        modality=chunk.modality,
        chunk_id=chunk.seq,
    )
    received = deserialize_message(serialize_message(message))
    assert isinstance(received, StreamMessage)
    return TimedChunk.from_dict(received.chunk)


def tool_response_through_session(runner: ToolRunner, calls: TimedChunk) -> TimedChunk:
    emitted: list[TimedChunk] = []
    context = SessionContext(
        session_identity=SessionIdentity("tool-session"),
        cancelled=threading.Event(),
        emit=emitted.append,
    )
    ToolHooks(runner).append(
        wire_chunk(calls), StagePayload("tool", OmniRequest(None), {}), context
    )
    (response,) = emitted
    return wire_chunk(response)


@pytest.mark.parametrize(
    "result",
    [
        pytest.param({1, 2}, id="set"),
        pytest.param(datetime.datetime(2026, 1, 1), id="datetime"),
        pytest.param(Decimal("1.5"), id="decimal"),
        pytest.param(UnprintableResult(), id="unprintable"),
        pytest.param({1: "private result"}, id="integer-key"),
        pytest.param({"nested": {None: "private result"}}, id="nested-null-key"),
        pytest.param({"1": 1, 1: 2}, id="colliding-keys"),
        pytest.param(b"private result", id="bytes"),
        pytest.param(bytearray(b"private result"), id="bytearray"),
        pytest.param(2**64, id="integer-overflow"),
        pytest.param(-(2**63) - 1, id="integer-underflow"),
        pytest.param(float("nan"), id="nan"),
        pytest.param([float("inf")], id="nested-infinity"),
        pytest.param(float("-inf"), id="negative-infinity"),
        pytest.param("\ud800", id="surrogate-value"),
        pytest.param({"\ud800": 1}, id="surrogate-key"),
        pytest.param(np.int64(1), id="numpy-integer"),
    ],
)
def test_invalid_tool_result_preserves_sibling_and_wire(
    result: object, caplog: pytest.LogCaptureFixture
) -> None:
    """An invalid tool result must not break transport or discard sibling results."""

    def invalid(arguments: Mapping[str, object]) -> object:
        return result

    def valid(arguments: Mapping[str, object]) -> dict[str, str]:
        return {"value": "private success"}

    calls = tool_call_chunk(
        [
            ToolCall(id="bad", name="invalid", arguments={"private argument": 1}),
            ToolCall(id="good", name="valid", arguments={}),
        ],
        turn=3,
    )
    with caplog.at_level("INFO"):
        received = tool_response_through_session(
            ToolRunner({"invalid": invalid, "valid": valid}), calls
        )
    assert received.turn == calls.turn
    assert received.seq == calls.seq
    assert received.payload["responses"] == [
        {"id": "bad", "name": "invalid", "response": {"error": "tool failed"}},
        {"id": "good", "name": "valid", "response": {"value": "private success"}},
    ]
    assert format_tool_response(received.payload["responses"]) == (
        '<TOOL_RESPONSE>[{"error": "tool failed"}, '
        '{"value": "private success"}]</TOOL_RESPONSE>'
    )
    assert "private" not in caplog.text


def test_valid_tool_result_keeps_prompt_text() -> None:
    """Validation preserves valid JSON, tuple arrays, aliases and dict subclasses."""
    shared = [True, None, 1.5]
    result = DictionaryWithBrokenItems(
        text="你好 <value>",
        arrays=(shared, shared),
        integer=2**64 - 1,
        minimum=-(2**63),
        number=np.float64(1.25),
    )

    def valid(arguments: Mapping[str, object]) -> object:
        return result

    received = tool_response_through_session(
        ToolRunner({"valid": valid}),
        tool_call_chunk([ToolCall(id="good", name="valid", arguments={})], 1),
    )
    assert format_tool_response(received.payload["responses"]) == (
        '<TOOL_RESPONSE>[{"text": "\\u4f60\\u597d <value>", '
        '"arrays": [[true, null, 1.5], [true, null, 1.5]], '
        '"integer": 18446744073709551615, "minimum": -9223372036854775808, '
        '"number": 1.25}]</TOOL_RESPONSE>'
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_tool_exception_with_broken_string_is_data(
    asynchronous: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """An exception whose string conversion fails must still become a tool response."""

    def failed(arguments: Mapping[str, object]) -> object:
        raise UnprintableToolError()

    async def failed_async(arguments: Mapping[str, object]) -> object:
        raise UnprintableToolError()

    runner = ToolRunner({"failed": failed_async if asynchronous else failed})
    response = await runner.respond(ToolCall(id="bad", name="failed", arguments={}))
    assert response.response == {"error": "tool failed"}
    assert "private" not in caplog.text


@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.asyncio
async def test_recursive_tool_results_are_rejected(cyclic: bool) -> None:
    """Cyclic and excessively nested results must become safe per-call errors."""
    result: list[object] = []
    if cyclic:
        result.append(result)
    else:
        for depth in range(65):
            result = [result]

    def recursive(arguments: Mapping[str, object]) -> object:
        return result

    runner = ToolRunner({"recursive": recursive})
    response = await runner.respond(ToolCall(id="bad", name="recursive", arguments={}))
    assert response.response == {"error": "tool failed"}


@pytest.mark.parametrize("depth", [64, 65])
@pytest.mark.asyncio
async def test_tool_result_nesting_boundary_survives_wire(depth: int) -> None:
    """The deepest supported result must still fit inside the full stream envelope."""
    result: object = "leaf"
    for level in range(depth):
        result = [result]

    async def nested(arguments: Mapping[str, object]) -> object:
        return result

    runner = ToolRunner({"nested": nested})
    response = await runner.respond(ToolCall(id="depth", name="nested", arguments={}))
    received = wire_chunk(tool_response_chunk([response], 1))
    expected = result if depth == 64 else {"error": "tool failed"}
    assert received.payload["responses"][0]["response"] == expected
    assert format_tool_response(received.payload["responses"]).startswith(
        "<TOOL_RESPONSE>"
    )
