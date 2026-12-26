"""Wordings that no pattern lists start and end dictation mode when the router model says so, and mentions do not."""

import asyncio
import json
from collections.abc import Callable

import httpx
import pytest
from gateway import router
from gateway.executor.tabs import Tabs
from gateway.session import routing
from gateway.session.gateway import Gateway
from gateway.session.phrases import DICTATION_MENTION, match_dictation_start


class Page:
    """Keeps what is typed into it."""

    url = "http://notes.test/"

    def __init__(self) -> None:
        self.keyboard = self
        self.typed: list[str] = []

    async def type(self, text: str) -> None:
        self.typed.append(text)


class Client:
    def __init__(self) -> None:
        self.modes: list[bool] = []

    async def send_text(self, text: str) -> None:
        event = json.loads(text)
        if event["type"] == "dictation":
            self.modes.append(event["on"])


def reply(name: str, **arguments: str) -> httpx.Response:
    function = {"name": name, "arguments": json.dumps(arguments)}
    call = {"id": "call", "type": "function", "function": function}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]}
    )


def say(
    monkeypatch: pytest.MonkeyPatch,
    texts: list[str],
    answer: Callable[[httpx.Request], httpx.Response],
    is_dictating: bool,
) -> tuple[Gateway, list[str], list[bool], list[dict]]:
    """Runs the texts through a gateway whose router model replies with answer."""
    requests: list[dict] = []

    async def go() -> tuple[Gateway, list[str], list[bool], list[dict]]:
        async def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            result = answer(request)
            return await result if asyncio.iscoroutine(result) else result

        page, client, gateway = Page(), Client(), Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        gateway.tabs = Tabs([page])
        gateway.clients.add(client)
        gateway.dictating = is_dictating

        async def describe() -> str:
            return "Tabs: [1] Notes (active)"

        async def allowed(*args) -> bool:
            return True

        async def read_pressed(*args) -> list[bool]:
            return [True]

        monkeypatch.setattr(gateway.tabs, "describe", describe)
        monkeypatch.setattr(routing.Executor, "read_pressed", read_pressed)
        monkeypatch.setattr(routing.Executor, "allowed", allowed)
        for text in texts:
            gateway.start_text(text, 0)
            await asyncio.wait_for(gateway.pending, timeout=10)
        await gateway.http.aclose()
        return gateway, page.typed, client.modes, requests

    monkeypatch.setattr(routing, "SPECULATE", False)
    return asyncio.run(go())


@pytest.mark.parametrize(
    ("text", "skip", "typed"),
    [
        ("Turn dictation on.", "", []),
        ("Turn dictation on.", "Turn dictation on.", []),
        ("打开听写", "", []),
        ("Turn dictation on. Buy milk.", "Turn dictation on", ["Buy milk."]),
        (
            "Turn dictation on: .NET 10 is out.",
            "turn dictation on",
            [".NET 10 is out."],
        ),
        ("打开听写，今天开会。", "打开听写", ["今天开会。"]),
        # The model did not copy the command, so nothing that may be a command is typed.
        ("Turn dictation on. Buy milk.", "Turn on dictation", []),
        ("Turn dictation on. Buy milk.", "Turn dictation o", []),
    ],
)
def test_the_router_starts_dictation(
    monkeypatch: pytest.MonkeyPatch, text: str, skip: str, typed: list[str]
) -> None:
    assert match_dictation_start(text) is None
    gateway, page, modes, requests = say(
        monkeypatch, [text], lambda _: reply("start_dictation_mode", skip=skip), False
    )
    assert (page, modes, gateway.dictating) == (typed, [True], True)
    # The question is part of the routing call that the words need anyway.
    assert len(requests) == 1


def test_dictation_in_traditional_chinese(monkeypatch: pytest.MonkeyPatch) -> None:
    """The commands were typed as text. What is dictated between them keeps its script."""

    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError("the router was asked")

    texts = ["開始聽寫。買牛奶。", "換行", "撤銷", "寫給媽媽。結束聽寫。"]
    gateway, page, modes, _ = say(monkeypatch, texts, refuse, False)
    assert (page, modes) == (["買牛奶。", "寫給媽媽。"], [True, False])


def test_a_mention_that_the_router_ignores_starts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, page, modes, _ = say(
        monkeypatch, ["Dictation is hard."], lambda _: reply("ignore"), False
    )
    assert (page, modes, gateway.dictating) == ([], [], False)


@pytest.mark.parametrize(
    ("text", "command", "typed", "stops"),
    [
        ("Turn dictation off.", "Turn dictation off.", [], True),
        ("关掉听写。", "关掉听写", [], True),
        ("Buy milk. Turn dictation off.", "turn dictation off", ["Buy milk."], True),
        ("明天开会。听写到这里。", "听写到这里。", ["明天开会。"], True),
        # The model did not copy the command, so no word is lost.
        (
            "Buy milk. Turn dictation off.",
            "stop",
            ["Buy milk. Turn dictation off."],
            False,
        ),
        ("Buy milk. Turn dictation off.", "", ["Buy milk. Turn dictation off."], False),
    ],
)
def test_the_router_ends_dictation(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    command: str,
    typed: list[str],
    stops: bool,
) -> None:
    gateway, page, modes, requests = say(
        monkeypatch,
        [text],
        lambda _: reply("stop_dictation_mode", command=command),
        True,
    )
    assert (page, modes, gateway.dictating) == (
        typed,
        [False] if stops else [],
        not stops,
    )
    assert len(requests) == 1


def fail(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("no server")


async def hang(request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(5)
    return reply("stop_dictation_mode", command="How do I turn dictation off?")


@pytest.mark.parametrize(
    "answer",
    [
        lambda _: reply("type_words"),
        lambda _: reply("look"),
        lambda _: httpx.Response(401),
        fail,
        hang,
    ],
    ids=["type_words", "unknown_tool", "refused", "no_server", "slow_server"],
)
def test_dictated_words_that_mention_dictation_are_typed(
    monkeypatch: pytest.MonkeyPatch, answer: Callable
) -> None:
    """Also without a usable answer: dictated words are never lost."""
    monkeypatch.setattr(routing, "DICTATION_ROUTE_TIMEOUT_S", 0.2)
    text = "How do I turn dictation off?"
    gateway, page, modes, _ = say(monkeypatch, [text], answer, True)
    assert (page, modes, gateway.dictating) == ([text], [], True)


@pytest.mark.parametrize(
    ("is_dictating", "texts", "modes"),
    [
        (False, ["Start dictation.", "Open GitHub", "Stop dictation."], [True, False]),
        (False, ["Start dictation.", "Buy milk.", "Stop dictation."], [True, False]),
        (False, ["开始听写", "记录一下明天开会。", "结束听写"], [True, False]),
    ],
)
def test_listed_phrases_and_ordinary_sentences_ask_no_model(
    monkeypatch: pytest.MonkeyPatch,
    is_dictating: bool,
    texts: list[str],
    modes: list[bool],
) -> None:
    _, page, seen, requests = say(monkeypatch, texts, fail, is_dictating)
    assert (page, seen, requests) == ([texts[1]], modes, [])


def test_only_a_mention_changes_the_router_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def tools(text: str) -> tuple[list[str], bool]:
        *_, requests = say(monkeypatch, [text], lambda _: reply("ignore"), False)
        names = [entry["function"]["name"] for entry in requests[0]["tools"]]
        return names, "start_dictation_mode" in requests[0]["messages"][0]["content"]

    listed = [entry["function"]["name"] for entry in router.ROUTER_TOOLS]
    assert tools("Scroll down a bit.") == (listed, False)
    assert tools("Turn dictation on.") == ([*listed, "start_dictation_mode"], True)


@pytest.mark.parametrize(
    ("text", "mentions"),
    [
        ("Turn dictation on", True),
        ("I am dictating", True),
        ("打开听写", True),
        ("The dictator spoke", False),
        ("下载记录", False),
    ],
)
def test_words_that_mention_dictation(text: str, mentions: bool) -> None:
    assert bool(DICTATION_MENTION.search(text)) is mentions
