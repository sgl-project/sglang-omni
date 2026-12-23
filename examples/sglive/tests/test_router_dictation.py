"""The router types the dictated words without the instruction words in front, in English as in Chinese."""

import asyncio
import json

import httpx
import pytest
from gateway.router import route_request


def dictation(text: str, skip: str) -> dict:
    """The route for text when the model calls dictate with this skip."""

    def reply(request: httpx.Request) -> httpx.Response:
        call = {
            "id": "call",
            "type": "function",
            "function": {"name": "dictate", "arguments": json.dumps({"skip": skip})},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(
            200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]}
        )

    async def go() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            return await route_request(
                http, "http://model/v1", "model", text, [], "Active window: Notes", ""
            )

    return asyncio.run(go())


@pytest.mark.parametrize(
    ("text", "skip", "typed"),
    [
        ("type hello world", "type", "hello world"),
        ("Type: meeting at three.", "Type:", "meeting at three."),
        ("Please write down buy milk", "Please write down", "buy milk"),
        (
            "Dictate the following: see you soon",
            "dictate the following",
            "see you soon",
        ),
        ("麻烦记一下明天交报告", "麻烦记一下", "明天交报告"),
    ],
)
def test_leaves_out_the_instruction_words(text, skip, typed):
    assert dictation(text, skip) == {"action": "type_text", "text": typed}


@pytest.mark.parametrize(
    ("text", "skip"),
    [
        ("DMV oil change tomorrow", "DMV"),
        ("Bob said hi", "Bob said"),
        ("D.M.V换机油。", "D.M.V"),
    ],
)
def test_keeps_words_that_are_not_an_instruction(text, skip):
    assert dictation(text, skip) == {"action": "type_text", "text": text}
