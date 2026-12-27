"""A spoken request is cleaned up for the screen model, and nothing else waits for that."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from gateway.executor import browser
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session import routing
from gateway.session.gateway import Gateway
from gateway.session.polish import without_cut_words
from patching import unfocused_page
from test_speculate import jpeg

SAID = "um open uh the red, no, the blue menu"
CLEAN = "Open the blue menu."
KEPT = "open the blue menu"


class Session:
    def __init__(self, route: dict, answer: httpx.Response | None = None) -> None:
        self.route = route
        self.answer = answer or httpx.Response(200, json={"text": CLEAN})
        self.polishing = asyncio.Event()
        self.may_answer = asyncio.Event()
        self.routed: list[str] = []
        self.planned: list[str] = []

    async def respond(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/polish")
        self.polishing.set()
        await self.may_answer.wait()
        return self.answer

    async def route_request(self, *args: object, **options: object) -> dict:
        self.routed.append(args[3])
        return self.route

    async def deltas(self, agent: Executor, client: object, image: str, text: str):
        self.planned.append(str(agent.messages) + text)
        yield "done ok"

    async def say(self, words: str | bytes) -> asyncio.Task:
        final = asyncio.Event()
        final.set()
        self.gateway.hold()
        self.gateway.pending = asyncio.create_task(
            self.gateway.handle_utterance(words, time.perf_counter(), final)
        )
        return self.gateway.pending

    def events(self, kind: str) -> list[dict]:
        sent = [call.args[0] for call in self.gateway.broadcast.await_args_list]
        return [event for event in sent if event["type"] == kind]


async def scenario(
    check, route: dict, answer=None, *, speculate: bool = True, polish: bool = True
) -> None:
    session = Session(route, answer)
    deltas = lambda agent, client, image, text: session.deltas(
        agent, client, image, text
    )
    with (
        patch.object(routing, "POLISH", polish),
        patch.object(routing, "SPECULATE", speculate),
        patch.object(routing, "route_request", session.route_request),
        patch.object(Executor, "deltas", deltas),
        patch.object(browser, "SETTLE_S", 0),
    ):
        session.gateway = gateway = Gateway()
        await gateway.http.aclose()
        gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(session.respond))
        page = unfocused_page()
        page.on = page.remove_listener = MagicMock()
        page.is_closed = MagicMock(return_value=False)
        page.screenshot.return_value = jpeg()
        gateway.tabs = Tabs([page])
        gateway.broadcast = AsyncMock()
        gateway.transcribe = AsyncMock(side_effect=lambda pcm: pcm.decode())
        try:
            await asyncio.wait_for(check(session), 10)
        finally:
            await gateway.http.aclose()


@pytest.mark.parametrize("speculate", [True, False])
def test_the_screen_model_gets_the_polished_request(speculate: bool) -> None:
    async def check(session: Session) -> None:
        request = await session.say(SAID.encode())
        await session.polishing.wait()
        await asyncio.sleep(0.05)
        assert session.routed == [SAID] and session.planned == []
        session.may_answer.set()
        await request
        assert f'says: "{KEPT}"' in session.planned[0]
        assert SAID not in session.planned[0]
        assert SAID in str(session.gateway.memory.lines())

    asyncio.run(scenario(check, {"action": "look"}, speculate=speculate))


@pytest.mark.parametrize("route", ["stop", "ignore", "type_text"])
def test_other_routes_do_not_wait(route: str) -> None:
    async def check(session: Session) -> None:
        session.gateway.fast = AsyncMock()
        await (await session.say(SAID.encode()))
        assert not session.may_answer.is_set() and session.planned == []
        if route == "type_text":
            assert session.gateway.fast.await_args.args[0]["text"] == SAID

    asyncio.run(scenario(check, {"action": route, "text": SAID}))


def test_a_stop_ends_a_request_that_is_being_polished() -> None:
    async def check(session: Session) -> None:
        request = await session.say(SAID.encode())
        await session.polishing.wait()
        await (await session.say(b"stop"))
        await asyncio.gather(request, return_exceptions=True)
        assert request.cancelled() and session.planned == []
        assert session.events("stopped")

    asyncio.run(scenario(check, {"action": "look"}))


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(404),
        httpx.Response(200, text="no json"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"text": "Open the green menu."}),
        None,
    ],
)
def test_without_an_answer_the_words_as_heard_are_planned(answer) -> None:
    async def check(session: Session) -> None:
        if answer is not None:
            session.may_answer.set()
        with patch.object(routing, "POLISH_TIMEOUT_S", 0.05 if answer is None else 3):
            await (await session.say(SAID.encode()))
        assert SAID in session.planned[0]

    asyncio.run(scenario(check, {"action": "look"}, answer))


@pytest.mark.parametrize(
    ("words", "polish"),
    [
        (SAID, True),
        (b"undo", True),
        (b"um type uh hello in the box", True),
        ("呃在消息框里輸入我觉得吧还行".encode(), True),
        (SAID.encode(), False),
    ],
)
def test_what_is_not_polished(words, polish) -> None:
    async def check(session: Session) -> None:
        session.gateway.fast = AsyncMock()
        await (await session.say(words))
        assert not session.polishing.is_set()

    asyncio.run(scenario(check, {"action": "look"}, polish=polish))


@pytest.mark.parametrize(
    ("said", "cleaned", "kept"),
    [
        ("嗯，把这个窗口最大化。", "把这个窗口最大化", "把这个窗口最大化。"),
        (
            "点一下红色的，哦不对，绿色的那个按钮",
            "点一下绿色的那个按钮。",
            "点一下绿色的那个按钮",
        ),
        (
            "I want to I want to close all Tabs",
            "I want to close all tabs.",
            "I want to close all Tabs",
        ),
        ("um open version 3.5", "Open version 3.5.", "open version 3.5"),
        # Another word, another order, an addition, the end cut off, nothing left, no words.
        ("嗯打开二零二六年总结", "打开2026年总结", None),
        ("the blue button uh click", "Click the blue button.", None),
        ("uh close it", "Close it now.", None),
        ("delete the file no wait don't", "Delete the file.", None),
        ("uh close it", "", None),
        ("...", "", None),
    ],
)
def test_a_clean_up_only_leaves_words_out(said, cleaned, kept) -> None:
    assert without_cut_words(said, cleaned) == (kept or said)
