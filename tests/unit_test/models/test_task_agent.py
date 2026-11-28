# SPDX-License-Identifier: Apache-2.0
"""The delegated task agent against a loopback OpenAI-compatible chat endpoint."""

import asyncio
import json

import pytest

from sglang_omni.config.tools import TaskAgentConfig
from sglang_omni.models.tools.agent import (
    SPOKEN_ANSWER_INSTRUCTIONS,
    TaskAgent,
    apology_for,
)
from tests.unit_test.fixtures.chat_endpoint import CHAT_MODEL, ChatEndpoint

RANDOM_NUMBER_TOOL = {
    "generate_random_number": {
        "function": {
            "name": "generate_random_number",
            "description": "Generate a random integer between min and max (inclusive).",
            "parameters": {
                "type": "object",
                "properties": {"min": {"type": "integer"}, "max": {"type": "integer"}},
                "required": ["min", "max"],
            },
        },
        "implementation": "examples.nemotron_voicechat.tools.generate_random_number",
    }
}

WEATHER_TASK = "查一下上海的天气。"


def tool_call(arguments: str, call_id: str = "call-0") -> dict[str, object]:
    return {
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "generate_random_number", "arguments": arguments},
            }
        ],
    }


def run_task(endpoint: ChatEndpoint, task: str, max_tool_rounds: int = 4) -> str:
    agent = TaskAgent(
        TaskAgentConfig(
            base_url=endpoint.base_url,
            model=CHAT_MODEL,
            tools=RANDOM_NUMBER_TOOL,
            chat_template_kwargs={"enable_thinking": True},
            max_tool_rounds=max_tool_rounds,
        )
    )
    return asyncio.run(agent.run(task))


@pytest.mark.parametrize(
    ("arguments", "tool_result"),
    [
        ('{"min": 7, "max": 7}', {"result": 7}),
        ("min 7 max 7", {"error": "arguments must be an object"}),
    ],
)
def test_tool_result_reaches_the_model_and_the_answer_is_reworded_without_tools(
    chat_endpoint: ChatEndpoint, arguments: str, tool_result: dict[str, object]
) -> None:
    chat_endpoint.replies += [
        tool_call(arguments),
        {"content": "The number is 7."},
        {"content": "  It's seven.  "},
    ]

    assert run_task(chat_endpoint, "Pick a number from 7 to 7.") == "It's seven."

    first, second, last = chat_endpoint.requests
    assert [tool["function"]["name"] for tool in first["tools"]] == [
        "generate_random_number"
    ]
    assert first["chat_template_kwargs"] == {"enable_thinking": True}
    assert second["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-0",
        "content": json.dumps(tool_result),
    }
    assert "tools" not in last
    assert last["messages"][-1] == {
        "role": "user",
        "content": SPOKEN_ANSWER_INSTRUCTIONS,
    }
    assert last["chat_template_kwargs"] == {"enable_thinking": False}


def test_tool_rounds_stop_at_the_limit_and_the_tool_results_are_still_reworded(
    chat_endpoint: ChatEndpoint,
) -> None:
    chat_endpoint.replies += [
        tool_call('{"min": 1, "max": 1}', "call-0"),
        tool_call('{"min": 2, "max": 2}', "call-1"),
        {"content": "One, then two."},
    ]

    assert run_task(chat_endpoint, "Keep picking.", max_tool_rounds=2) == (
        "One, then two."
    )

    assert ["tools" in request for request in chat_endpoint.requests] == [
        True,
        True,
        False,
    ]
    assert chat_endpoint.requests[-1]["messages"][-2] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": json.dumps({"result": 2}),
    }


@pytest.mark.parametrize(
    ("spoken_reply", "answer"),
    [
        (
            "上海晴，四到十五度。\n</think>\n\n上海今天晴，气温3.9到14.6度。",
            "上海今天晴，气温3.9到14.6度。",
        ),
        ("上海晴，四到十五度。\n</think>\n", apology_for(WEATHER_TASK)),
    ],
)
def test_reasoning_the_model_ends_inside_the_spoken_answer_is_not_spoken(
    chat_endpoint: ChatEndpoint, spoken_reply: str, answer: str
) -> None:
    chat_endpoint.replies += [{"content": "Done."}, {"content": spoken_reply}]

    assert run_task(chat_endpoint, WEATHER_TASK) == answer


@pytest.mark.parametrize(
    ("replies", "task", "is_chinese"),
    [
        ([500], "查询上海今天的天气情况。", True),
        ([500], "Check the weather in Shanghai.", False),
        ([{"content": "Done."}, {"content": " "}], "查一下上海的天气。", True),
    ],
)
def test_a_failed_or_blank_answer_becomes_an_apology_in_the_language_of_the_task(
    chat_endpoint: ChatEndpoint,
    replies: list[dict[str, object] | int],
    task: str,
    is_chinese: bool,
) -> None:
    chat_endpoint.replies += replies

    answer = run_task(chat_endpoint, task)

    assert answer.strip()
    assert any("一" <= character <= "鿿" for character in answer) == is_chinese
