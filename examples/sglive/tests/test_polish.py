"""What the user says is cleaned up as a dictation, and that text is the request. A stop never waits for it."""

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
from gateway.session.memory import EventKind
from patching import unfocused_page
from test_speculate import jpeg

SAID = "um open uh the red, no, the voct menu"
CLEAN = "Open the Voxt menu."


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
        return {**self.route, "text": args[3]}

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
        # The words as heard say what to do, in case the clean-up lost a "no, don't".
        assert f'says: "{SAID}"' in session.planned[0]
        assert f'cleaned up: "{CLEAN}"' in session.planned[0]
        assert SAID not in str(session.gateway.memory.lines())
        assert CLEAN in str(session.gateway.memory.lines())
        assert [event["text"] for event in session.events("user_text")] == [SAID, CLEAN]
        assert [event["text"] for event in session.events("task")] == [CLEAN]

    asyncio.run(scenario(check, {"action": "look"}, speculate=speculate))


@pytest.mark.parametrize(
    ("last", "alone", "with_history"),
    [
        (EventKind.RESULT, True, False),
        (EventKind.RESULT, False, True),
        (EventKind.INTERRUPTION, True, True),
    ],
)
def test_polishing_keeps_the_history_of_the_adopted_request(
    last: EventKind, alone: bool, with_history: bool
) -> None:
    async def check(session: Session) -> None:
        memory = session.gateway.memory
        memory.record(EventKind.INSTRUCTION, "Select the folder.")
        memory.record(last, "Previous step")
        request = await session.say(SAID.encode())
        await session.polishing.wait()
        if last is EventKind.INTERRUPTION:
            # An update during cleanup must not enter the already prepared prompt.
            memory.record(EventKind.ACTION, "Late update")
        session.may_answer.set()
        await request
        assert session.routed == [SAID]
        plan = session.planned[-1]
        assert ("Previous step" in plan) == with_history
        assert "Late update" not in plan and plan.count(SAID) == 1
        assert plan.count("The user now says:") == 1
        assert f'The user now says: "{SAID}"' in plan and plan.count(CLEAN) == 1
        assert [line for line in memory.lines() if line.startswith("User:")][-1] == (
            f'User: "{CLEAN}"'
        )

    asyncio.run(scenario(check, {"action": "look", "alone": alone}))


@pytest.mark.parametrize("route", ["stop", "ignore"])
def test_other_routes_do_not_wait(route: str) -> None:
    async def check(session: Session) -> None:
        session.gateway.fast = AsyncMock()
        await (await session.say(SAID.encode()))
        assert not session.may_answer.is_set() and session.planned == []
        assert session.events("user_text")[-1]["text"] == SAID

    asyncio.run(scenario(check, {"action": route}))


@pytest.mark.parametrize("again", ["type_text", "ignore"])
def test_the_text_to_type_comes_from_the_polished_request(again: str) -> None:
    async def check(session: Session) -> None:
        session.gateway.fast = AsyncMock()
        request = await session.say(SAID.encode())
        await session.polishing.wait()
        await asyncio.sleep(0.05)
        assert session.routed == [SAID]
        session.route = {"action": again}
        session.may_answer.set()
        await request
        assert session.routed == [SAID, CLEAN]
        assert CLEAN in str(session.gateway.memory.lines())
        if again == "type_text":
            assert session.gateway.fast.await_args.args[0]["text"] == CLEAN
        else:
            # The two disagree, so nothing is typed blindly: the screen model gets the request.
            session.gateway.fast.assert_not_awaited()
            assert CLEAN in session.planned[-1]

    asyncio.run(scenario(check, {"action": "type_text"}))


@pytest.mark.parametrize(
    ("words", "typed"), [("um tell the voct team", CLEAN), ("undo", None)]
)
def test_dictation_mode_types_the_polished_words(words: str, typed: str | None) -> None:
    async def check(session: Session) -> None:
        gateway = session.gateway
        gateway.dictating, gateway.fast = True, AsyncMock(return_value=True)
        if typed:
            session.may_answer.set()
        await (await session.say(words.encode()))
        action = gateway.fast.await_args.args[0]
        assert action.get("text") == typed and session.routed == []
        assert session.polishing.is_set() == bool(typed)
        assert session.events("user_text")[-1]["text"] == (typed or words)

    asyncio.run(scenario(check, {"action": "look"}))


def test_the_answer_to_a_question_is_polished() -> None:
    async def check(session: Session) -> None:
        gateway = session.gateway
        gateway.clients.add(object())
        session.may_answer.set()
        gateway.answer_question = AsyncMock()
        gateway.pending_question = asyncio.get_running_loop().create_future()
        with (
            patch.object(gateway, "owns_question", return_value=True),
            # A spoken reply answers only with the router's verdict that it is one.
            patch.object(routing, "judge_for_task", AsyncMock(return_value="change")),
        ):
            await (await session.say(SAID.encode()))
        assert gateway.answer_question.await_args.args[1] == CLEAN

    asyncio.run(scenario(check, {"action": "look"}))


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
        httpx.Response(200, json={"text": " "}),
        None,
    ],
)
def test_without_an_answer_the_words_as_heard_are_used(answer) -> None:
    async def check(session: Session) -> None:
        if answer is not None:
            session.may_answer.set()
        with patch.object(routing, "POLISH_TIMEOUT_S", 0.05 if answer is None else 5):
            await (await session.say(SAID.encode()))
        assert SAID in session.planned[0]

    asyncio.run(scenario(check, {"action": "look"}, answer))


@pytest.mark.parametrize(
    ("words", "polish"),
    [
        (SAID, True),
        (b"undo", True),
        (SAID.encode(), False),
    ],
)
def test_what_is_not_polished(words, polish) -> None:
    async def check(session: Session) -> None:
        session.gateway.fast = AsyncMock()
        await (await session.say(words))
        assert not session.polishing.is_set()

    asyncio.run(scenario(check, {"action": "look"}, polish=polish))


def test_the_user_is_told_what_a_request_waits_for() -> None:
    async def check(session: Session) -> None:
        request = await session.say(SAID.encode())
        await session.polishing.wait()
        assert session.events("phase")[-1]["phase"] == "polishing"
        session.may_answer.set()
        await request
        phases = [event["phase"] for event in session.events("phase")]
        assert phases[phases.index("polishing") + 1] == "routing"

    asyncio.run(scenario(check, {"action": "look"}))
