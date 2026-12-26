"""A typed request with an id is named by its events, and ends with exactly one ended event."""

import asyncio
import json
import re
from array import array
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import websockets
from gateway import server
from gateway.config import Settings
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from patching import judge_by, patch_all
from playwright.async_api import Error as PlaywrightError

TYPE = {"action": "type", "text": "hello"}
STOP = {"type": "stop"}


def text(words: str, request: object = None) -> dict:
    return {"type": "text", "text": words} | ({"id": request} if request else {})


def composing(on: bool) -> dict:
    return {"type": "composing", "on": on}


class Socket:
    """A connected client. Messages sent together arrive with no event loop step between them."""

    def __init__(self) -> None:
        self.headers: dict[str, str] = {}
        self.inbox: asyncio.Queue[dict] = asyncio.Queue()
        self.events: list[dict] = []
        self.accept = AsyncMock()

    def send(self, *messages: dict) -> None:
        for message in messages:
            self.inbox.put_nowait(
                {"type": "websocket.receive", "text": json.dumps(message)}
            )

    def leave(self) -> None:
        self.inbox.put_nowait({"type": "websocket.disconnect"})

    async def receive(self) -> dict:
        return await self.inbox.get()

    async def send_text(self, line: str) -> None:
        self.events.append(json.loads(line))

    def of(self, kind: str) -> list[dict]:
        return [event for event in self.events if event["type"] == kind]

    def ended(self) -> list[str]:
        return [event["request"] for event in self.of("ended")]


async def until(condition: Callable[[], object]) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(poll(), timeout=2)


class Session:
    """The real gateway behind a socket, with scripted routes and tasks. The task work acts once for each allowed step."""

    def __init__(self) -> None:
        self.gateway = Gateway()
        self.socket = Socket()
        self.resume_route = asyncio.Event()
        self.steps = asyncio.Semaphore(0)
        self.acted: list[str] = []
        self.failure: Exception = ValueError("no such model")
        self.answer = "Friday"

    async def route(
        self,
        http,
        url,
        model,
        words: str,
        *context,
        allow_stop: bool = False,
    ) -> dict:
        if words in ("route slowly", "work slowly"):
            await self.resume_route.wait()
        else:
            pass
        if words == "Any progress?":
            return {"action": "ignore"}
        else:
            return {"action": "ignore" if words == "chat" else "look"}

    async def run(self, agent: Executor, task: str) -> None:
        name = re.search(r'now says: "(\w+)', task)[1]
        if name == "fail":
            raise self.failure
        if name == "ask":
            assert await agent.ask("Which day?") == self.answer
        while name == "work":
            await self.steps.acquire()
            if not await agent.allowed(TYPE, None):
                return
            self.acted.append(name)
        if not await agent.allowed({**TYPE, "risky": name == "send"}, None):
            return
        self.acted.append(name)
        await agent.emit({"type": "done", "status": "completed", "answer": name})


@asynccontextmanager
async def connected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, speculate: bool = False
) -> AsyncIterator[tuple[Session, Socket]]:
    session = Session()
    gateway, socket = session.gateway, session.socket
    gateway.tabs = Tabs([AsyncMock()])

    async def is_risky(
        agent: Executor, action: dict, focus: object | None = None
    ) -> bool:
        return action.get("risky", False)

    for name, value in {
        "gateway": gateway,
        "DESKTOP": False,
        "MACOS": False,
        "FRONT_WS": "",
        "LISTEN_AHEAD": False,
        "SPECULATE": speculate,
        "SESSION_LOG": tmp_path / "session.jsonl",
        "route_request": session.route,
        "judge_for_task": judge_by(session.route),
    }.items():
        patch_all(monkeypatch, "session", name, value)
    monkeypatch.setattr(Executor, "run", lambda agent, task: session.run(agent, task))
    monkeypatch.setattr(Executor, "is_risky", is_risky)
    serving = asyncio.create_task(server.client_socket(socket))
    try:
        yield session, socket
    finally:
        socket.leave()
        await asyncio.wait_for(serving, timeout=2)
        await gateway.stop("shutdown")
        await gateway.http.aclose()


@pytest.mark.parametrize("speculate", [False, True])
def test_events_name_their_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, speculate: bool
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path, speculate) as (session, socket):
            for request in ("a", "b"):
                socket.send(text("open the form", request))
                await until(lambda: request in socket.ended())
            types = ["user_text", "phase", "task", "phase", "done", "ended"]
            assert [(event["type"], event.get("request")) for event in socket.events] == [
                ("ready", None),
                *((kind, request) for request in ("a", "b") for kind in types),
            ]  # fmt: skip

    asyncio.run(run())


def seen(kind: str) -> Callable[[Socket], object]:
    return lambda socket: socket.of(kind)


ROUTING = {"type": "phase", "phase": "routing", "request": "a"}
ANSWER = {"type": "question_response", "id": 1, "text": "Friday"}


def replacement(request: object) -> dict:
    return ANSWER | {"text": "new task: open", "request": request}


# Each case lists what the client sends at once, what it waits for, what it then sends, and how the requests end.
CASES = {
    "done": ([text("open", "a")], None, [], {"a": "done"}),
    "ignored": ([text("chat", "a")], None, [], {"a": "ignored"}),
    "error": ([text("fail", "a")], None, [], {"a": "error"}),
    "declined": (
        [text("send", "a")],
        seen("confirm_request"),
        [{"type": "confirm", "id": 1, "ok": False}],
        {"a": "declined"},
    ),
    "stop button": ([text("work", "a")], seen("task"), [STOP], {"a": None}),
    "stop word": (
        [text("work", "a")],
        seen("task"),
        [text("停", "b")],
        {"a": None, "b": None},
    ),
    "dictation on": ([text("开始听写", "a")], None, [], {"a": "dictation"}),
    "dictation off": (
        [text("开始听写", "a")],
        seen("ended"),
        [text("结束听写", "b")],
        {"a": "dictation", "b": "dictation"},
    ),
    "answer to a question": (
        [text("ask", "a")],
        seen("assistant_message"),
        [text("Friday", "b")],
        {"b": "question_answered", "a": "done"},
    ),
    "words as a question closes": (
        [text("ask", "a")],
        seen("assistant_message"),
        [text("Monday", "b"), ANSWER],
        {"b": None, "a": "done"},
    ),
    "answer that names a request": (
        [text("ask", "a")],
        seen("assistant_message"),
        [ANSWER | {"request": "b"}],
        {"a": "done"},
    ),
    "answer that replaces the task": (
        [text("ask", "a")],
        seen("assistant_message"),
        [replacement("b")],
        {"a": None, "b": "done"},
    ),
    "two answers that replace the task": (
        [text("ask", "a")],
        seen("assistant_message"),
        [replacement("b"), replacement("c")],
        {"a": None, "b": None, "c": "done"},
    ),
    "stop behind an answer that replaces the task": (
        [text("ask", "a")],
        seen("assistant_message"),
        [replacement("b"), STOP],
        {"a": None, "b": None},
    ),
    "replaced while running": (
        [text("work", "a")],
        seen("task"),
        [text("open", "b")],
        {"a": None, "b": "done"},
    ),
    "replaced while routed": (
        [text("route slowly", "a")],
        lambda socket: ROUTING in socket.events,
        [text("open", "b")],
        {"a": None, "b": "done"},
    ),
    "cancelled before its first step": (
        [text("open", "a"), text("open", "b")],
        None,
        [],
        {"a": None, "b": "done"},
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_a_request_ends_exactly_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
) -> None:
    first, awaited, then, outcomes = CASES[case]

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(*first)
            if awaited:
                await until(lambda: awaited(socket))
            socket.send(*then)
            await until(lambda: set(socket.ended()) == set(outcomes))
            await asyncio.sleep(0.02)
        assert sorted(socket.ended()) == sorted(outcomes)
        results = ("done", "ignored", "error", "declined", "dictation", "question_answered")  # fmt: skip
        for request, outcome in outcomes.items():
            own = [e["type"] for e in socket.events if e.get("request") == request]
            assert own[-1] == "ended"
            assert [kind for kind in own if kind in results] == (
                [outcome] if outcome else []
            )

    asyncio.run(run())


def test_a_stop_ends_only_the_request_before_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            socket.send(STOP, text("work", "b"))
            await until(lambda: len(socket.of("task")) == 2)
            await asyncio.sleep(0.02)
            assert socket.ended() == ["a"]
            assert [event.get("request") for event in socket.of("stopped")] == [None]

    asyncio.run(run())


def test_an_ignored_follow_up_leaves_the_task_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            socket.send(text("chat", "b"))
            await until(lambda: socket.ended() == ["b"])
            session.steps.release()
            await until(lambda: session.acted == ["work"])
            assert socket.ended() == ["b"]

    asyncio.run(run())


def test_words_with_an_id_are_judged_against_the_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The router took a remark for a request, and the task that was running ended as superseded."""

    async def judge(http, url, model, words: str, *context) -> str:
        return {"nice weather": "ignore", "open": "other"}[words]

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            patch_all(monkeypatch, "session", "judge_for_task", judge)
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            socket.send(text("nice weather", "b"))
            await until(lambda: socket.ended() == ["b"])
            socket.send(text("open", "c"))
            await until(lambda: socket.ended() == ["b", "c"])
            session.steps.release()
            await until(lambda: session.acted == ["work"])
            assert socket.ended() == ["b", "c"]
            assert [event["request"] for event in socket.of("task")] == ["a"]

    asyncio.run(run())


def test_speech_that_interrupts_a_routed_text_names_it_before_it_ends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("route slowly", "a"))
            await until(lambda: session.gateway.pending)
            await session.gateway.on_mic(array("h", [2000] * 2048).tobytes())
            await until(socket.ended)
            named = [
                (event["type"], event.get("reason"))
                for event in socket.events
                if event.get("request") == "a"
            ]
            assert named[-2:] == [("ignored", "interrupted_by_speech"), ("ended", None)]

    asyncio.run(run())


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (httpx.ConnectError("refused"), "model"),
        (PlaywrightError("Screen capture timed out"), "screen"),
        (ValueError("no such route"), "internal"),
        (PlaywrightError('Keyboard.press: Unknown key: "Nope"'), "internal"),
        (PlaywrightError("unknown key 'nope'"), "internal"),
        (PlaywrightError("Unknown macOS shortcut 'nope'"), "internal"),
        (PlaywrightError("Unknown macOS keys to hold 'nope'"), "internal"),
    ],
)
def test_an_error_says_what_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: Exception, code: str
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            session.failure = failure
            socket.send(text("fail", "a"))
            await until(lambda: "a" in socket.ended())
            (error,) = socket.of("error")
            assert error["code"] == code
            assert error["message"] == f"{type(failure).__name__}: {failure}"

    asyncio.run(run())


def test_on_a_mac_the_client_window_may_answer_a_question(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without this, the click on an answer stopped the task as input of the user."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            patch_all(monkeypatch, "session", "MACOS", True)
            monitor = Mock(client_process_id=None)
            session.gateway.tabs.page.monitor = monitor
            socket.send({"type": "hello", "pid": 77}, text("ask", "a"))
            await until(lambda: socket.of("assistant_message"))
            assert monitor.client_process_id == 77
            socket.send(ANSWER)
            await until(lambda: "a" in socket.ended())
            assert monitor.client_process_id is None
            assert socket.of("done")

    asyncio.run(run())


@pytest.mark.parametrize("request_id", [None, "x" * 65])
@pytest.mark.parametrize("owner", ["a", None])
def test_a_reply_starts_no_task_that_its_client_cannot_follow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    owner: str | None,
    request_id: str | None,
) -> None:
    """Without a valid request id in the reply, a task that it started would have none either."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            reply = replacement(request_id)
            session.answer = reply["text"]
            socket.send(text("ask", owner))
            await until(lambda: socket.of("assistant_message"))
            socket.send(reply)
            await until(lambda: socket.of("done"))
            assert session.acted == (["ask"] if owner else ["open"])
            assert all(event.get("request") == owner for event in socket.of("task"))

    asyncio.run(run())


def test_a_text_with_an_id_replaces_the_task_that_asks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("ask", "a"))
            await until(lambda: socket.of("assistant_message"))
            socket.send(text("new task: open", "b"))
            await until(lambda: len(socket.ended()) == 2)
            assert session.acted == ["open"]
            assert socket.ended() == ["a", "b"]
            assert [event["request"] for event in socket.of("task")] == ["a", "b"]

    asyncio.run(run())


@pytest.mark.parametrize("owner", ["a", None])
@pytest.mark.parametrize("request_id", ["b", None])
def test_a_text_with_an_id_never_approves(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    owner: str | None,
    request_id: str | None,
) -> None:
    """Its client answers with confirm, so its words are a request of their own."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("send", owner))
            await until(lambda: socket.of("confirm_request"))
            socket.send(text("yes", request_id))
            await until(lambda: socket.of("done"))
            assert session.acted == (["yes"] if request_id else ["send"])
            assert session.gateway.pending_confirm is None

    asyncio.run(run())


@pytest.mark.parametrize("then", ["replaced", "resumed", "client left"])
def test_composing_holds_the_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, then: str
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            socket.send(composing(True))
            await until(socket.inbox.empty)
            session.steps.release()
            await asyncio.sleep(0.02)
            assert session.acted == []
            if then == "replaced":
                socket.send(text("open", "b"), composing(False))
                await until(lambda: "b" in socket.ended())
                assert session.acted == ["open"]
                return
            if then == "resumed":
                socket.send(composing(False))
            else:
                socket.leave()
            await until(lambda: session.acted == ["work"])
            assert socket.ended() == []

    asyncio.run(run())


@pytest.mark.parametrize("leaves", [False, True])
def test_the_hold_lasts_until_no_client_composes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, leaves: bool
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            other = Socket()
            serving = asyncio.create_task(server.client_socket(other))
            for client in (socket, other):
                client.send(composing(True))
                await until(client.inbox.empty)
            if not leaves:
                other.send(composing(False))
                await until(other.inbox.empty)
            other.leave()
            await asyncio.wait_for(serving, timeout=2)
            session.steps.release()
            await asyncio.sleep(0.02)
            assert session.acted == []
            socket.send(composing(False))
            await until(lambda: session.acted == ["work"])

    asyncio.run(run())


@pytest.mark.parametrize(
    ("reconnect_first", "slow_tts"), [(False, False), (True, False), (False, True)]
)
def test_a_late_route_cannot_share_progress_with_the_next_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reconnect_first: bool,
    slow_tts: bool,
) -> None:
    """A new client could ask about a task whose last client left during routing."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            patch_all(monkeypatch, "session", "settings", Settings(task_progress=True))
            socket.send(text("work slowly"))
            await until(lambda: socket.of("phase"))
            drained = asyncio.Event()
            if slow_tts:
                session.gateway.tts = AsyncMock()

                async def cancel(reason: str, **options: bool) -> None:
                    await drained.wait()

                session.gateway.tts.cancel.side_effect = cancel
            else:
                pass
            socket.leave()
            await until(lambda: not session.gateway.clients)

            if not reconnect_first:
                session.resume_route.set()
                await until(lambda: session.gateway.task)
            else:
                pass

            other = Socket()
            serving = asyncio.create_task(server.client_socket(other))
            try:
                await until(lambda: other.of("ready"))
                session.resume_route.set()
                session.steps.release()
                await until(lambda: session.acted == ["work"])
                other.send(text("Any progress?"))
                await until(
                    lambda: other.of("ignored") or other.of("assistant_message")
                )
                assert not other.of("assistant_message")
                assert other.of("ignored") == [
                    {"type": "ignored", "text": "Any progress?"}
                ]
            finally:
                drained.set()
                other.leave()
                await asyncio.wait_for(serving, timeout=2)

    asyncio.run(run())


@pytest.mark.parametrize("request_id", [None, "", "x" * 65, 7, ["a"]])
def test_a_request_without_a_valid_id_gets_the_events_it_always_got(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request_id: object
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send({"type": "text", "text": "open", "id": request_id})
            await until(lambda: socket.of("done"))
            await asyncio.sleep(0.02)
            assert socket.events == [
                {"type": "ready", "screen": "browser"},
                {"type": "user_text", "text": "open", "partial": False},
                {"type": "phase", "phase": "routing"},
                {"type": "task", "text": "open", "route": "look"},
                {"type": "phase", "phase": "observing"},
                {"type": "done", "status": "completed", "answer": "open"},
            ]

    asyncio.run(run())


def test_only_the_last_browser_leaving_ends_the_realtime_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reconnect during TTS cleanup could receive the previous visitor's realtime captions."""

    async def run() -> None:
        fronts: asyncio.Queue[websockets.ServerConnection] = asyncio.Queue()

        async def serve(front: websockets.ServerConnection) -> None:
            await front.recv()
            await front.send('{"type":"session.updated"}')
            fronts.put_nowait(front)
            await front.wait_closed()

        async with (
            websockets.serve(serve, "127.0.0.1", 0) as listener,
            connected(monkeypatch, tmp_path) as (session, first),
        ):
            port = listener.sockets[0].getsockname()[1]
            patch_all(monkeypatch, "session", "FRONT_WS", f"ws://127.0.0.1:{port}")
            await until(lambda: first.of("front_ready"))
            old = fronts.get_nowait()
            other = Socket()
            other_task = asyncio.create_task(server.client_socket(other))
            await until(lambda: other.of("ready"))
            first.leave()
            await until(lambda: first not in session.gateway.clients)
            await old.send(
                '{"type":"response.output_audio_transcript.delta","delta":"shared"}'
            )
            await until(lambda: other.of("front_text"))

            closing = asyncio.Event()
            resume = asyncio.Event()

            async def cancel(reason: str, **options: bool) -> None:
                closing.set()
                await resume.wait()

            session.gateway.tts = AsyncMock()
            session.gateway.tts.cancel.side_effect = cancel
            other.leave()
            await asyncio.wait_for(closing.wait(), timeout=2)
            new = Socket()
            serving = asyncio.create_task(server.client_socket(new))
            try:
                await until(lambda: new.of("ready"))
                await asyncio.wait_for(old.wait_closed(), timeout=2)
                resume.set()
                await asyncio.wait_for(other_task, timeout=2)
                await until(lambda: new.of("front_ready"))
                current = fronts.get_nowait()
                await current.send(
                    '{"type":"response.output_audio_transcript.delta","delta":"fresh"}'
                )
                await until(lambda: new.of("front_text"))
                assert new.of("front_text") == [{"type": "front_text", "text": "fresh"}]
            finally:
                resume.set()
                new.leave()
                await asyncio.wait_for(other_task, timeout=2)
                await asyncio.wait_for(serving, timeout=2)
                await session.gateway.close_front()

    asyncio.run(run())


def test_a_closed_front_is_no_error_of_the_request_that_finds_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            session.gateway.front = Mock(send=AsyncMock(side_effect=OSError("gone")))
            socket.send(text("open", "b"))
            await until(lambda: "b" in socket.ended())
            assert socket.of("error") == [
                {"type": "error", "message": "front closed: gone"}
            ]
            assert [event["request"] for event in socket.of("done")] == ["b"]

    asyncio.run(run())


def test_ready_is_the_first_message_on_the_desktop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            patch_all(monkeypatch, "session", "DESKTOP", True)
            monkeypatch.setattr(server, "local_client", lambda socket: True)
            await until(lambda: socket.of("mic_state"))
            assert socket.events[0] == {"type": "ready", "screen": "desktop"}

    asyncio.run(run())


def spoken(words: str, request: str, conversation: object) -> dict:
    return text(words, request) | {"conversation": conversation}


def test_each_conversation_has_its_own_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            prompts: list[str] = []
            act = session.run

            async def noted(agent: Executor, task: str) -> None:
                prompts.append(task)
                await act(agent, task)

            session.run = noted
            for request, words, conversation in (
                ("a", "first", "one"),
                ("b", "second", "two"),
                ("c", "third", "one"),
                ("d", "fourth", None),
            ):
                socket.send(spoken(words, request, conversation))
                await until(lambda: request in socket.ended())
            assert ["first" in prompt for prompt in prompts] == [
                True,
                False,
                True,
                False,
            ]
            assert not any("second" in prompt for prompt in prompts[2:])
            session.gateway.forget_conversations()
            socket.send(spoken("fifth", "e", "one"))
            await until(lambda: "e" in socket.ended())
            assert "first" not in prompts[-1]

    asyncio.run(run())


@pytest.mark.parametrize("words", ["work", "route slowly", "ask"])
def test_another_conversation_ends_the_task_and_keeps_out_of_its_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, words: str
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(spoken(words, "a", "one"))
            await until(lambda: ROUTING in socket.events)
            await asyncio.sleep(0.02)
            socket.send(spoken("open", "b", "two"))
            await until(lambda: "b" in socket.ended())
            assert socket.ended() == ["a", "b"]
            assert session.acted == ["open"]
            memory = session.gateway.memory.lines()
            assert memory == ['User: "open"', "  you: done open"]

    asyncio.run(run())


def test_dictation_goes_on_in_another_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(spoken("开始听写", "a", "one"))
            await until(lambda: "a" in socket.ended())
            socket.send(spoken("open", "b", "two"))
            await until(lambda: "b" in socket.ended())
            assert session.gateway.dictating

    asyncio.run(run())


def test_the_oldest_conversation_is_forgotten_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, _):
            gateway = session.gateway
            for name in [str(number) for number in range(30)]:
                await gateway.open_conversation(name)
            assert len(gateway.other_memories) == 19
            assert "10" in gateway.other_memories and "9" not in gateway.other_memories

    asyncio.run(run())


class Listener:
    """A client that keeps every event."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send_text(self, line: str) -> None:
        self.events.append(json.loads(line))

    def calls(self) -> dict[str, dict]:
        return {
            event["id"]: event for event in self.events if event["type"] == "model_call"
        }


def router_reply(name: str) -> httpx.Response:
    function = {"name": name, "arguments": "{}"}
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call", "type": "function", "function": function}],
    }
    return httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]}
    )


@asynccontextmanager
async def model_servers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> AsyncIterator[tuple[Gateway, Listener, list[str]]]:
    """A gateway whose speech recognition hears "look at this" and whose router ignores it.

    Yields the id that each model request carried, in the order the requests were sent.
    """
    sent_ids: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/transcriptions"):
            sent_ids.append(request.headers["x-request-id"])
            return httpx.Response(200, json={"text": "look at this"})
        else:
            sent_ids.append(json.loads(request.content)["rid"])
            return router_reply("ignore")

    for name, value in {
        "DESKTOP": False,
        "MACOS": False,
        "FRONT_WS": "",
        "LISTEN_AHEAD": False,
        "SPECULATE": False,
        "SESSION_LOG": tmp_path / "session.jsonl",
    }.items():
        patch_all(monkeypatch, "session", name, value)
    gateway, listener = Gateway(), Listener()
    await gateway.http.aclose()
    gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    gateway.tabs = Tabs([AsyncMock()])
    gateway.clients.add(listener)
    try:
        yield gateway, listener, sent_ids
    finally:
        await gateway.stop("shutdown")
        await gateway.http.aclose()


def chunk(level: int) -> bytes:
    return array("h", [level] * 2048).tobytes()


def test_each_model_request_carries_the_id_of_its_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model server's records of a request can be found from the gateway's: the id sent is the id recorded,
    one utterance's speech recognition and routing share its turn, and the next utterance has its own.
    """

    async def run() -> None:
        async with model_servers(monkeypatch, tmp_path) as (
            gateway,
            listener,
            sent_ids,
        ):
            for _ in range(2):
                for level in [4000] * 3 + [0] * 6:
                    await gateway.on_mic(chunk(level))
                await asyncio.wait_for(gateway.pending or asyncio.sleep(0), timeout=2)
                await until(
                    lambda: listener.calls().keys() >= set(sent_ids) and sent_ids
                )
            calls = listener.calls()
            assert [calls[call_id]["kind"] for call_id in sent_ids] == [
                "asr",
                "route",
            ] * 2
            turns = [calls[call_id]["turn"] for call_id in sent_ids]
            assert turns[0] == turns[1] != turns[2] == turns[3]
            assert all(
                0 < call["sent_ns"] <= call["ended_ns"] for call in calls.values()
            )

    asyncio.run(run())


def test_a_typed_request_names_its_model_calls_after_its_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The client's request id is the turn of the calls made for it."""

    async def run() -> None:
        async with model_servers(monkeypatch, tmp_path) as (
            gateway,
            listener,
            sent_ids,
        ):
            gateway.start_text("look at this", 0, request_id="voxt-7")
            await asyncio.wait_for(gateway.pending, timeout=2)
            [call] = listener.calls().values()
            assert (call["turn"], call["kind"], [call["id"]]) == (
                "voxt-7",
                "route",
                sent_ids,
            )

    asyncio.run(run())
