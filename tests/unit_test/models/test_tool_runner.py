# SPDX-License-Identifier: Apache-2.0
"""Validation, wire round-trip, and fault isolation for ToolRunner and ToolHooks."""

import datetime
import decimal
import json
import logging
import threading
from collections.abc import ItemsView, Mapping

import numpy as np
import pytest

from sglang_omni.models.nemotron_voicechat.tools import format_tool_response
from sglang_omni.models.tools.runner import (
    INVALID_TOOL_RESPONSE_ERROR,
    TOOL_EXECUTION_ERROR,
    ToolFunction,
    ToolRunner,
)
from sglang_omni.models.tools.session import ToolHooks
from sglang_omni.pipeline.control_plane import deserialize_message, serialize_message
from sglang_omni.proto.messages import StreamMessage
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import TOOL, TOOL_CALL
from sglang_omni.proto.tools import ToolResponse, tool_responses_of
from sglang_omni.scheduling.session import SessionContext


class BrokenReprObject:
    """Object whose string formatting fails if touched."""

    def __repr__(self) -> str:
        raise RuntimeError("repr failed")

    def __str__(self) -> str:
        raise RuntimeError("str failed")


class BrokenStrError(Exception):
    """Exception whose __str__ itself raises."""

    def __str__(self) -> str:
        raise RuntimeError("error str failed")


class RaisingItemsDict(dict[str, object]):
    """Dict subclass whose items() raises during iteration."""

    def items(self) -> ItemsView[str, object]:
        raise RuntimeError("items failed")


def run_tool_round_trip(
    tools: dict[str, ToolFunction],
    calls: list[dict[str, object]],
    *,
    turn: int = 3,
    max_response_depth: int = 64,
    max_response_bytes: int = 1024 * 1024,
) -> tuple[TimedChunk, list[ToolResponse], str]:
    """Run ToolHooks, control-plane MsgPack round-trip, and VoiceChat formatter."""
    emitted: list[TimedChunk] = []
    runner = ToolRunner(
        tools,
        max_response_depth=max_response_depth,
        max_response_bytes=max_response_bytes,
    )
    hooks = ToolHooks(runner)
    context = SessionContext(
        session_identity=SessionIdentity("session-a"),
        cancelled=threading.Event(),
        emit=emitted.append,
    )
    call_chunk = TimedChunk(
        TOOL,
        100,
        0,
        1,
        {"calls": calls},
        format=TOOL_CALL,
        turn=turn,
    )
    hooks.append(call_chunk, StagePayload("unit-1", OmniRequest(None), {}), context)
    assert len(emitted) == 1
    response_chunk = emitted[0]
    wire_message = StreamMessage(
        request_id="request-1",
        from_stage="tool",
        chunk=response_chunk.to_dict(),
        stage_name="tool",
        modality=TOOL,
        chunk_id=0,
    )
    decoded_message = deserialize_message(serialize_message(wire_message))
    assert isinstance(decoded_message, StreamMessage)
    decoded_chunk = TimedChunk.from_dict(decoded_message.chunk)
    parsed_responses = tool_responses_of(decoded_chunk)
    formatted_text = format_tool_response(decoded_chunk.payload["responses"])
    return decoded_chunk, parsed_responses, formatted_text


def make_cyclic_list() -> list[object]:
    values: list[object] = []
    values.append(values)
    return values


def make_cyclic_dict() -> dict[str, object]:
    mapping: dict[str, object] = {}
    mapping["self"] = mapping
    return mapping


def make_nested_list(depth: int) -> object:
    current: object = 1
    for _ in range(depth):
        current = [current]
    return current


def make_shared_dag() -> list[dict[str, int]]:
    shared = {"x": 1}
    return [shared, shared]


@pytest.mark.parametrize(
    ("raw_result", "expected_response", "expected_json"),
    [
        (None, None, "null"),
        (True, True, "true"),
        (False, False, "false"),
        (0, 0, "0"),
        (-(1 << 63), -(1 << 63), str(-(1 << 63))),
        (1 << 63, 1 << 63, str(1 << 63)),
        ((1 << 64) - 1, (1 << 64) - 1, str((1 << 64) - 1)),
        (3.5, 3.5, "3.5"),
        (np.float64(2.25), 2.25, "2.25"),
        ("hello 世界", "hello 世界", json.dumps("hello 世界")),
        ((1, (2, "a")), [1, [2, "a"]], '[1, [2, "a"]]'),
        ({"a": [1, {"b": True}]}, {"a": [1, {"b": True}]}, '{"a": [1, {"b": true}]}'),
        (make_shared_dag(), [{"x": 1}, {"x": 1}], '[{"x": 1}, {"x": 1}]'),
    ],
)
def test_valid_tool_results_round_trip_through_control_plane_and_formatter(
    raw_result: object,
    expected_response: object,
    expected_json: str,
) -> None:
    """Valid JSON-compatible tool results preserve exact values and prompt text across wire boundaries."""
    decoded_chunk, parsed_responses, formatted_text = run_tool_round_trip(
        {"lookup": lambda arguments, value=raw_result: value},
        [{"id": "call_1_0", "name": "lookup", "arguments": {}}],
        turn=5,
    )
    assert decoded_chunk.turn == 5
    assert len(parsed_responses) == 1
    assert parsed_responses[0].id == "call_1_0"
    assert parsed_responses[0].name == "lookup"
    assert parsed_responses[0].response == expected_response
    assert formatted_text == f"<TOOL_RESPONSE>[{expected_json}]</TOOL_RESPONSE>"


@pytest.mark.parametrize(
    "invalid_result",
    [
        pytest.param({1, 2}, id="set"),
        pytest.param(frozenset({1, 2}), id="frozenset"),
        pytest.param(datetime.datetime(2026, 1, 1), id="datetime"),
        pytest.param(decimal.Decimal("1.25"), id="decimal"),
        pytest.param(BrokenReprObject(), id="broken-repr-object"),
        pytest.param(np.int64(7), id="numpy-int64"),
        pytest.param(np.bool_(True), id="numpy-bool"),
        pytest.param(np.array([1, 2]), id="numpy-ndarray"),
        pytest.param(1 << 64, id="int-above-uint64"),
        pytest.param(-(1 << 63) - 1, id="int-below-int64"),
        pytest.param(float("nan"), id="float-nan"),
        pytest.param(float("inf"), id="float-inf"),
        pytest.param(float("-inf"), id="float-neg-inf"),
        pytest.param(np.float64("nan"), id="numpy-float64-nan"),
        pytest.param(b"\x00", id="bytes"),
        pytest.param(bytearray(b"x"), id="bytearray"),
        pytest.param("\ud800", id="lone-surrogate-value"),
        pytest.param({"\ud800": 1}, id="lone-surrogate-key"),
        pytest.param({1: "Monday"}, id="int-map-key"),
        pytest.param({"nested": {None: 1}}, id="nested-none-map-key"),
        pytest.param({(1, 2): "x"}, id="tuple-map-key"),
        pytest.param({b"k": "v"}, id="bytes-map-key"),
        pytest.param({True: "yes"}, id="bool-map-key"),
        pytest.param(RaisingItemsDict({"a": 1}), id="dict-subclass-raising-items"),
        pytest.param(make_cyclic_list(), id="cyclic-list"),
        pytest.param(make_cyclic_dict(), id="cyclic-dict"),
        pytest.param(make_nested_list(9), id="exceeds-depth"),
    ],
)
def test_invalid_tool_results_become_fixed_error_and_round_trip_safely(
    invalid_result: object,
) -> None:
    """Regression for #6429: invalid tool values cannot crash MsgPack pack, strict unpack, or JSON formatting."""
    _, parsed_responses, formatted_text = run_tool_round_trip(
        {"lookup": lambda arguments, value=invalid_result: value},
        [{"id": "call_1_0", "name": "lookup", "arguments": {}}],
        max_response_depth=8,
    )
    assert len(parsed_responses) == 1
    assert parsed_responses[0].response == {"error": INVALID_TOOL_RESPONSE_ERROR}
    expected_error = json.dumps({"error": INVALID_TOOL_RESPONSE_ERROR})
    assert formatted_text == f"<TOOL_RESPONSE>[{expected_error}]</TOOL_RESPONSE>"


@pytest.mark.parametrize(
    "raised_error",
    [
        pytest.param(ValueError("secret-error-text"), id="plain-exception"),
        pytest.param(ValueError("\ud800"), id="surrogate-in-exception"),
        pytest.param(BrokenStrError(), id="broken-str-exception"),
    ],
)
def test_tool_exceptions_return_fixed_error_and_omit_sensitive_text_from_logs(
    raised_error: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression for #6429: tool exceptions yield a fixed wire-safe error even when str(error) fails, and logs omit arguments, results, and exception text."""

    def failing_tool(arguments: Mapping[str, object]) -> object:
        raise raised_error

    async def async_ok_tool(arguments: Mapping[str, object]) -> object:
        return {"token": "secret-result-value"}

    caplog.set_level(logging.INFO)
    _, parsed_responses, _ = run_tool_round_trip(
        {"fail": failing_tool, "ok": async_ok_tool},
        [
            {"id": "call_1_0", "name": "fail", "arguments": {"secret": "secret-arg-1"}},
            {"id": "call_1_1", "name": "ok", "arguments": {"secret": "secret-arg-2"}},
        ],
    )
    assert parsed_responses[0].response == {"error": TOOL_EXECUTION_ERROR}
    assert parsed_responses[1].response == {"token": "secret-result-value"}
    logged_output = caplog.text
    assert "secret-error-text" not in logged_output
    assert "secret-arg-1" not in logged_output
    assert "secret-arg-2" not in logged_output
    assert "secret-result-value" not in logged_output


def test_sibling_calls_preserve_successes_order_ids_and_turn_when_one_call_fails() -> (
    None
):
    """Regression for #6429: invalid or raising calls are isolated per call without losing sibling successes or metadata."""

    def raise_broken(arguments: Mapping[str, object]) -> object:
        raise BrokenStrError()

    decoded_chunk, parsed_responses, formatted_text = run_tool_round_trip(
        {
            "weather": lambda arguments: {"temp": 21},
            "bad_map": lambda arguments: {1: "Monday"},
            "broken": raise_broken,
            "coords": lambda arguments: (10, 20),
        },
        [
            {"id": "call_7_0", "name": "weather", "arguments": {}},
            {"id": "call_7_1", "name": "bad_map", "arguments": {}},
            {"id": "call_7_2", "name": "broken", "arguments": {}},
            {"id": "call_7_3", "name": "coords", "arguments": {}},
        ],
        turn=7,
    )
    assert decoded_chunk.turn == 7
    assert [(response.id, response.name) for response in parsed_responses] == [
        ("call_7_0", "weather"),
        ("call_7_1", "bad_map"),
        ("call_7_2", "broken"),
        ("call_7_3", "coords"),
    ]
    assert [response.response for response in parsed_responses] == [
        {"temp": 21},
        {"error": INVALID_TOOL_RESPONSE_ERROR},
        {"error": TOOL_EXECUTION_ERROR},
        [10, 20],
    ]
    expected_items = [
        json.dumps({"temp": 21}),
        json.dumps({"error": INVALID_TOOL_RESPONSE_ERROR}),
        json.dumps({"error": TOOL_EXECUTION_ERROR}),
        json.dumps([10, 20]),
    ]
    expected_body = ", ".join(expected_items)
    assert formatted_text == f"<TOOL_RESPONSE>[{expected_body}]</TOOL_RESPONSE>"


def test_byte_budget_bounds_oversized_calls_dag_bombs_and_sibling_batches() -> None:
    """Byte limits reject oversized responses and DAG bombs without starving valid sibling calls, and cap cumulative batch size."""

    def dag_bomb(arguments: Mapping[str, object]) -> object:
        current: object = "x" * 64
        for _ in range(20):
            current = [current, current]
        return current

    _, parsed_responses, _ = run_tool_round_trip(
        {
            "huge": lambda arguments: "a" * 300,
            "bomb": dag_bomb,
            "first_ok": lambda arguments: {"text": "b" * 120},
            "second_over_budget": lambda arguments: {"text": "c" * 120},
        },
        [
            {"id": "call_1_0", "name": "huge", "arguments": {}},
            {"id": "call_1_1", "name": "bomb", "arguments": {}},
            {"id": "call_1_2", "name": "first_ok", "arguments": {}},
            {"id": "call_1_3", "name": "second_over_budget", "arguments": {}},
        ],
        max_response_bytes=200,
    )
    assert [response.response for response in parsed_responses] == [
        {"error": INVALID_TOOL_RESPONSE_ERROR},
        {"error": INVALID_TOOL_RESPONSE_ERROR},
        {"text": "b" * 120},
        {"error": INVALID_TOOL_RESPONSE_ERROR},
    ]
