"""What SGLive's own bar and the log say about a request that failed."""

from __future__ import annotations

import asyncio

import anthropic
import httpx
import pytest
from gateway.desktop.system_prompts import (
    SYSTEM_PROMPT_MESSAGE,
    WINDOWS_SYSTEM_PROMPT_MESSAGE,
)
from gateway.executor.browser import UserActed
from gateway.executor.checks import Unanswered
from gateway.executor.model import BrokenReply, FilteredReply
from gateway.session import failures
from gateway.session.gateway import ModelClient
from playwright.async_api import Error as PlaywrightError

REQUEST = httpx.Request("POST", "http://model.example/v1/chat/completions")
KEY = "sk-test-key-of-the-user"


def refusals(status_code: int) -> list[Exception]:
    response = httpx.Response(status_code, request=REQUEST)
    return [
        httpx.HTTPStatusError("error body", request=REQUEST, response=response),
        anthropic.APIStatusError("error body", response=response, body=None),
    ]


@pytest.mark.parametrize(
    ("errors", "words"),
    [
        (refusals(401) + refusals(403), "拒绝了 API Key"),
        (refusals(429), "额度已用完"),
        (refusals(404) + refusals(500), "模型服务出错"),
        (
            [
                httpx.ConnectError("All connection attempts failed"),
                httpx.ConnectTimeout("timed out"),
                httpx.RemoteProtocolError("closed"),
                anthropic.APIConnectionError(request=REQUEST),
            ],
            "无法连接模型",
        ),
        (
            [httpx.ReadTimeout("timed out"), anthropic.APITimeoutError(REQUEST)],
            "响应超时",
        ),
        (
            [
                PlaywrightError('Keyboard.press: Unknown key: "Nope"'),
                PlaywrightError("Unknown macOS shortcut 'nope'"),
            ],
            "不支持此按键",
        ),
        (
            [PlaywrightError("Lost desktop control permission or input monitoring")],
            "屏幕录制或输入监控权限",
        ),
        (
            [PlaywrightError("Input monitoring stopped, though it is allowed")],
            "关掉再打开",
        ),
        (
            [
                PlaywrightError(SYSTEM_PROMPT_MESSAGE),
                PlaywrightError(WINDOWS_SYSTEM_PROMPT_MESSAGE),
            ],
            "系统对话框",
        ),
        ([Unanswered("The app did not confirm AXPress")], "操作可能已完成"),
        ([UserActed()], "再说一遍"),
        ([BrokenReply("abort")], "多次中断"),
        ([FilteredReply("content_filter")], "内容过滤"),
        ([ValueError("no such route"), PlaywrightError("No display")], "请重试"),
    ],
)
def test_the_bar_says_which_service_failed(errors: list[Exception], words: str) -> None:
    for error in errors:
        sentence = failures.failure_sentence(error, is_recognizing=False, chinese=True)
        assert words in sentence and str(error) not in sentence
        assert len(sentence) <= 39, "the bar shows one line"
        english = failures.failure_sentence(error, is_recognizing=False, chinese=False)
        assert english.isascii() and str(error) not in english
        assert len(english) <= 78, "the bar shows one line"
        for chinese, start in ((True, "语音识别失败"), (False, "Speech recognition")):
            speech_sentence = failures.failure_sentence(error, True, chinese)
            assert speech_sentence.startswith(start)


def test_the_log_line_has_no_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    address = "http://127.0.0.1:50123/secret-of-the-address/v1"
    monkeypatch.setattr(failures, "ASR_URL", address)
    monkeypatch.setenv("EXECUTOR_API_KEY", KEY)
    error = httpx.ConnectError(f"no route to {address}/audio\nwith Bearer {KEY}")
    assert failures.failure_log_line(error) == (
        "SGLive could not do a request: ConnectError: "
        "no route to http://127.0.0.1:50123[hidden]/v1/audio with Bearer [hidden]"
    )


@pytest.mark.parametrize("error_type", [ValueError, PlaywrightError])
def test_the_log_line_does_not_quote_the_user(error_type: type[Exception]) -> None:
    """The log is for sending to others, and these errors can hold what was said."""
    with pytest.raises(error_type) as caught:
        raise error_type("Application not found: 'my secret note to Anna'")
    line = failures.failure_log_line(caught.value)
    assert line.startswith(
        f"{failures.LOG_PREFIX}{error_type.__name__} in test_failures.py:"
    )
    assert "Anna" not in line


@pytest.mark.parametrize(
    "body,reason",
    [
        ({"error": {"message": "Unknown field: rid"}}, "(rid) "),
        ({"message": "1 error: rid, input_value='call Anna'"}, "(rid) "),
        ({"message": "Invalid messages[0].content: call Anna"}, "(messages) "),
        ({"detail": "Bad rid in messages, call Anna"}, "(rid, messages) "),
        ({"detail": "Invalid message: call Anna"}, ""),
        (
            {"error": {"message": "call Anna", "type": "bad_request", "code": 400}},
            "(bad_request) ",
        ),
        ({"type": "call Anna", "code": KEY, "message": "rid"}, "([hidden], rid) "),
        (["no reason"], ""),
    ],
)
def test_the_log_line_says_why_the_server_refused_a_stream(
    monkeypatch: pytest.MonkeyPatch, body: object, reason: str
) -> None:
    monkeypatch.setenv("EXECUTOR_API_KEY", KEY)

    async def run() -> None:
        answer = httpx.MockTransport(lambda request: httpx.Response(400, json=body))
        async with ModelClient(transport=answer) as client:
            async with client.stream(
                "POST", "http://model/v1", json={"rid": "1", "messages": ["call Anna"]}
            ) as reply:
                reply.raise_for_status()

    with pytest.raises(httpx.HTTPStatusError) as caught:
        asyncio.run(run())
    line = failures.failure_log_line(caught.value)
    assert line.startswith(
        f"{failures.LOG_PREFIX}HTTPStatusError: {reason}Client error '400 Bad Request'"
    )
    assert "Anna" not in line and KEY[:8] not in line


def test_the_log_line_of_a_refused_upload_hides_every_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recognizer gets the speech as an upload, whose body httpx cannot read again."""
    monkeypatch.setenv("VISION_API_KEY", KEY)
    reason = {"error": {"message": f"Bad key {KEY} for call Anna", "code": KEY}}

    class Refusal(httpx.AsyncBaseTransport):
        """Leaves the body of the request unread, which httpx.MockTransport does not."""

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json=reason)

    async def run() -> None:
        async with ModelClient(transport=Refusal()) as client:
            reply = await client.post("http://model/v1", files={"file": b"speech"})
            reply.raise_for_status()

    with pytest.raises(httpx.HTTPStatusError) as caught:
        asyncio.run(run())
    line = failures.failure_log_line(caught.value)
    assert "HTTPStatusError: ([hidden]) Client error '400 Bad Request'" in line
