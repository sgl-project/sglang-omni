"""The router types the dictated words without the instruction words in front, in English as in Chinese."""

import asyncio
import json

import httpx
import pytest
from gateway import router


@pytest.mark.parametrize(
    ("text", "typed"),
    [
        ("输入框在哪里？", None),
        ("输入框是哪个", None),
        ("输入框清空", None),
        ("输入框里填张三", None),
        ("输入框填张三", None),
        ("输入法切换到英文", None),
        ("输入法切回中文", None),
        ("输入法改为英文", None),
        ("输入法怎么切换？", None),
        ("输入法的设置在哪？", None),
        ("输入法换一下", None),
        ("输入法打不出中文", None),
        ("输入法国", "法国"),
        ("输入，框清空", "框清空"),
        ("输入法语单词 bonjour", "法语单词 bonjour"),
        ("输入框架设计", "框架设计"),
        ("输入，框在哪里？", "框在哪里？"),
        ("写下输入法切换到英文", "输入法切换到英文"),
    ],
)
def test_desktop_leaves_input_field_and_input_method_requests_to_the_router(
    monkeypatch: pytest.MonkeyPatch, text: str, typed: str | None
) -> None:
    """The desktop typed 框在哪里？ when the user asked where the input field was."""
    monkeypatch.setattr(router, "DESKTOP", True)
    assert router.instant(text) == (
        {"action": "type_text", "text": typed} if typed is not None else None
    )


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
            return await router.route_request(
                http, "http://model/v1", "model", text, [], "Active window: Notes", ""
            )

    return asyncio.run(go())


@pytest.mark.parametrize(
    ("text", "skip", "typed"),
    [
        ("type hello world", "type", "hello world"),
        ("Type你好", "type", "你好"),
        ("Type: meeting at three.", "Type:", "meeting at three."),
        ("Please write down buy milk", "Please write down", "buy milk"),
        (
            "Dictate the following: see you soon",
            "dictate the following",
            "see you soon",
        ),
        ("麻烦记一下明天交报告", "麻烦记一下", "明天交报告"),
        ("请记录，下午三点出发", "请记录", "下午三点出发"),
        ("记录，下午三点出发", "记录", "下午三点出发"),
        ("Can you write down eggs and flour.", "Can you write down", "eggs and flour."),
        ("帮忙记一下，下午开会", "帮忙记一下", "下午开会"),
        ("Please type in eggs and flour.", "Please type in", "eggs and flour."),
        ("Please type information here.", "Please type in", "information here."),
        ("Write download instructions.", "write down", "download instructions."),
        ("帮我记个事，明天交房租", "帮我记个事", "明天交房租"),
    ],
)
def test_leaves_out_the_instruction_words(text, skip, typed):
    assert dictation(text, skip) == {"action": "type_text", "text": typed}


@pytest.mark.parametrize(
    ("text", "skip"),
    [
        ("Type information here.", "Type it"),
        ("DMV oil change tomorrow", "DMV"),
        ("Bob said hi", "Bob said"),
        ("D.M.V换机油。", "D.M.V"),
        ("记得保存小票。", "记得"),
        ("记得保存小票。", "记"),
        ("记录显示昨天有雨", "记录显示"),
        ("记录显示昨天有雨", "记录"),
        ("记录表明设备正常。", "记录"),
        ("输入框里的字太小了。", "输入"),
        ("输入框是哪个？", "输入框"),
        ("输入法打不出中文。", "输入"),
        ("输入法切换到了英文。", "输入法"),
        ("帮我输入法换成中文", "帮我输入"),
        ("TypeScript is useful.", "type"),
        ("Type hello", "Ty"),
    ],
)
def test_keeps_words_that_are_not_an_instruction(text, skip):
    assert dictation(text, skip) == {"action": "type_text", "text": text}
