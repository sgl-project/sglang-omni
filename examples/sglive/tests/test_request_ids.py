"""A typed request with an id is named by its events, and ends with exactly one ended event."""

import asyncio
import json
import re
import time
from array import array
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import websockets
from gateway import config, server
from gateway.bar.state import Bar, button_command
from gateway.config import Settings
from gateway.desktop.permissions import capture_error, control_error
from gateway.executor.executor import IGNORED, Executor, Ignored
from gateway.executor.prefill import FramePrefill
from gateway.executor.requests import model_call, start_turn
from gateway.executor.tabs import Tabs
from gateway.router import route_request
from gateway.session import first_words, routing
from gateway.session.failures import failure_sentence
from gateway.session.front import REQUEST_ID
from gateway.session.gateway import Gateway
from gateway.session.routing import WaitingRequest
from gateway.supervised import SupervisedServer
from patching import judge_by, patch_all
from playwright.async_api import Error as PlaywrightError

TYPE = {"action": "type", "text": "hello"}
STOP = {"type": "stop"}
OPEN_REQUEST = WaitingRequest("open", from_text=True)
CHECK_REQUEST = WaitingRequest("check", from_text=True)
ALLOWED = {"accessibility": True, "screen_recording": True, "input_monitoring": True}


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
        self.route_started = asyncio.Event()
        self.steps = asyncio.Semaphore(0)
        self.acted: list[str] = []
        self.failure: Exception = ValueError("no such model")
        self.answer = "Friday"
        self.candidate_started = asyncio.Event()
        self.candidate_gate = asyncio.Event()
        self.finish_original = asyncio.Event()

    async def route(
        self,
        http,
        url,
        model,
        words: str,
        *context,
        allow_stop: bool = False,
        **options: object,
    ) -> dict:
        if words == "judge failure":
            raise self.failure
        else:
            pass
        if words in ("route slowly", "work slowly"):
            self.route_started.set()
            await self.resume_route.wait()
        else:
            pass
        if words == "Any progress?":
            return {"action": "ignore"}
        else:
            return {"action": "ignore" if words == "chat" else "look"}

    async def run(self, agent: Executor, task: str) -> Ignored | None:
        name = re.search(r'now says: "(\w+)', task)[1]
        if name == "fail":
            raise self.failure
        if name == "chatter":
            return IGNORED
        if name == "badreply":
            await agent.emit(
                {"type": "done", "status": "failed", "answer": "No command"}
            )
            return None
        if name in ("slowchange", "slowignore", "slowfailure"):
            self.candidate_started.set()
            await self.candidate_gate.wait()
            if name == "slowignore":
                return IGNORED
            elif name == "slowfailure":
                raise self.failure
            else:
                pass
        else:
            pass
        if agent.accept_request is not None:
            await agent.accept_request()
            agent.accept_request = None
        else:
            pass
        if name == "ask":
            assert await agent.ask("Which day?") == self.answer
        if name == "finishing":
            await self.finish_original.wait()
            await agent.emit({"type": "done", "status": "completed", "answer": name})
            return None
        else:
            pass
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
        "settings": Settings(speech_in_steps=False),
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
            diagnostics = []
            session.gateway.observer = diagnostics.append
            for request in ("a", "b"):
                socket.send(text("open the form", request))
                await until(lambda: request in socket.ended())
            types = ["user_text", "phase", "task", "phase", "done", "ended"]
            timings = [
                event for event in diagnostics if event["type"] == "routing_timing"
            ]
            assert [event.get("request") for event in timings] == ["a", "b"]
            assert [(event["type"], event.get("request")) for event in socket.events] == [
                ("ready", None),
                *((kind, request) for request in ("a", "b") for kind in types),
            ]  # fmt: skip

    asyncio.run(run())


def test_browser_keeps_text_when_the_question_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An early command answered an unseen question and a second reply was silently dropped."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("ask") | {"question_id": 0})
            await until(lambda: socket.of("assistant_message"))
            socket.send(
                text("Open notes") | {"question_id": 0},
                text("Friday") | {"question_id": 1},
                text("Read notes") | {"question_id": 1},
            )
            await until(lambda: socket.of("done"))
            assert [event["text"] for event in socket.of("question_changed")] == [
                "Open notes",
                "Read notes",
            ]
            assert [event["text"] for event in socket.of("question_answered")] == [
                "Friday"
            ]
            assert session.acted == ["ask"]

    asyncio.run(run())


def test_browser_answers_the_open_question_in_its_own_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("ask", "a") | {"conversation": "work"})
            await until(lambda: socket.of("assistant_message"))
            socket.send(text("Friday") | {"question_id": 1})
            await until(
                lambda: socket.of("question_answered") or socket.of("question_changed")
            )
            assert session.gateway.conversation == "work"
            assert socket.of("question_answered")[0]["text"] == "Friday"
            await until(lambda: socket.of("done"))

    asyncio.run(run())


def test_second_browser_reply_keeps_its_text_during_the_first_broadcast(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("ask") | {"conversation": "work"})
            await until(lambda: socket.of("assistant_message"))
            started, release = asyncio.Event(), asyncio.Event()
            broadcast = session.gateway.broadcast

            async def hold_answer(event):
                if event["type"] == "user_text" and event["text"] == "Friday":
                    started.set()
                    await release.wait()
                await broadcast(event)

            monkeypatch.setattr(session.gateway, "broadcast", hold_answer)
            first = asyncio.create_task(session.gateway.answer_question(1, "Friday"))
            try:
                await until(started.is_set)
                socket.send(
                    text("Monday") | {"question_id": 1},
                    text("Open notes") | {"question_id": 0},
                )
                await until(lambda: len(socket.of("question_changed")) == 2)
                assert [e["text"] for e in socket.of("question_changed")] == [
                    "Monday",
                    "Open notes",
                ]
                assert session.gateway.conversation == "work"
            finally:
                release.set()
                await first
            await until(lambda: socket.of("done"))
            assert [e["text"] for e in socket.of("question_answered")] == ["Friday"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "error, sentence, chinese, is_told",
    [
        (
            control_error(ALLOWED | {"input_monitoring": False}),
            "needs Acc",
            "输入监控权限",
            True,
        ),
        (control_error(ALLOWED), "open it again", "请关掉再打开", False),
        (
            capture_error(Mock(code=lambda: -3801)),
            "Screen Recording",
            "屏幕录制",
            True,
        ),
        (capture_error(Mock(code=lambda: -3805)), "", "", False),
        (capture_error(None), "", "", False),
    ],
    ids=["permission", "monitor", "screen declined", "screen busy", "no picture"],
)
def test_the_supervisor_hears_of_a_lost_permission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: PlaywrightError,
    sentence: str,
    chinese: str,
    is_told: bool,
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            heard = []
            server = Mock(supervisor=Mock(send=heard.append))
            session.gateway.observer = lambda event: SupervisedServer.observe(
                server, event
            )
            monkeypatch.setattr(Executor, "run", AsyncMock(side_effect=error))
            socket.send(text("open the form", "a"))
            await until(lambda: "a" in socket.ended())
            assert len(socket.of("error")) == 1
            assert sentence in failure_sentence(error, False, chinese=False)
            assert chinese in failure_sentence(error, False, chinese=True)
            assert ({"event": "lost_permission"} in heard) is is_told

    asyncio.run(run())


def test_a_delegated_task_tells_of_a_lost_permission(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            shown = Settings(speech_in_steps=False)
            # Settings refuses the native client where there is no Mac.
            vars(shown).update(supervised=True, native_client=True)
            patch_all(monkeypatch, "session", "settings", shown)
            heard = []
            session.gateway.observer = heard.append
            lost = control_error(ALLOWED | {"accessibility": False})
            monkeypatch.setattr(Executor, "run", AsyncMock(side_effect=lost))
            session.gateway.start_delegated_task("call-1", "open the form", 0.0)
            await until(lambda: socket.of("error"))
            await until(lambda: {"type": "lost_permission"} in heard)
            assert "needs Accessibility" in socket.of("error")[0]["message"]

    asyncio.run(run())


@pytest.mark.parametrize("is_delegated", [False, True])
def test_a_stopped_input_monitor_is_told_without_another_try(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, is_delegated: bool
) -> None:
    """Only a restart helps, so the retries kept the user waiting for that advice."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            again = AsyncMock()
            monkeypatch.setattr(
                Executor, "run", AsyncMock(side_effect=control_error(ALLOWED))
            )
            monkeypatch.setattr(Executor, "can_resume", lambda _: True)
            monkeypatch.setattr(Executor, "resume", again)
            if is_delegated:
                session.gateway.start_delegated_task("call-1", "open the form", 0.0)
            else:
                socket.send(text("open the form", "a"))
            await until(lambda: socket.of("error"))
            again.assert_not_called()

    asyncio.run(run())


def test_a_lost_permission_does_not_end_a_paused_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            heard = []
            server = Mock(supervisor=Mock(send=heard.append))
            session.gateway.observer = lambda event: SupervisedServer.observe(
                server, event
            )
            session.failure = control_error(ALLOWED | {"accessibility": False})
            socket.send(text("work", "a"))
            await until(lambda: session.gateway.executor is not None)
            socket.send(text("judge failure", "b"))
            await until(lambda: socket.of("error"))
            assert session.gateway.paused_change
            assert {"event": "lost_permission"} not in heard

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

    async def judge(http, url, model, words: str, *context, **options) -> str:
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


def test_a_sound_does_not_interrupt_a_routed_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            session.gateway.transcribe = AsyncMock(return_value="")
            socket.send(text("route slowly", "a"))
            await until(lambda: session.gateway.pending)
            await microphone_utterance(session.gateway)
            session.resume_route.set()
            await until(socket.ended)
            assert session.acted == ["route"]
            assert [event["reason"] for event in socket.of("ignored")] == ["no_speech"]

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


@pytest.mark.parametrize("invalid_id", [True, 1.0])
def test_only_an_integer_id_can_confirm_an_action(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, invalid_id: bool | float
) -> None:
    """A JSON boolean or float used to approve the first action before its real reply."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            socket.send(text("send", "a"))
            await until(lambda: socket.of("confirm_request"))
            socket.send({"type": "confirm", "id": invalid_id, "ok": True})
            socket.send({"type": "confirm", "id": 1, "ok": False})
            await until(lambda: "a" in socket.ended())
            assert session.acted == []
            assert socket.of("declined")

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
                    {"type": "ignored", "text": "Any progress?", "from_text": True}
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
                {"type": "error", "message": "front closed: gone", "terminal": False}
            ]
            assert [event["request"] for event in socket.of("done")] == ["b"]

    asyncio.run(run())


def test_a_front_that_closes_leaves_the_bar_its_stop_button(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The realtime server closes a full or idle session with code 1008 while the task goes on."""

    async def run() -> None:
        async def serve(front: websockets.ServerConnection) -> None:
            await front.recv()
            await front.send('{"type":"session.updated"}')
            await front.close(1008, "context_limit")

        async with (
            websockets.serve(serve, "127.0.0.1", 0) as listener,
            connected(monkeypatch, tmp_path) as (session, socket),
        ):
            port = listener.sockets[0].getsockname()[1]
            patch_all(monkeypatch, "session", "FRONT_WS", f"ws://127.0.0.1:{port}")
            await until(lambda: socket.of("error"))
            bar = Bar()
            bar.apply({"type": "session_state", "connected": True})
            bar.apply({"type": "task", "text": "find a flight", "route": "look"})
            assert button_command(bar.apply(socket.of("error")[0])) == "stop"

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


@pytest.mark.parametrize("is_native", [False, True])
def test_a_change_that_failed_is_told_in_the_language_of_the_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, is_native: bool
) -> None:
    """A page never sets the language of the bar, so a task that was asked for in Chinese was paused in English.

    is_native: the native client names the reason in a sentence of its own, which takes the same language.
    """

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            if is_native:
                native = routing.settings.model_copy(
                    update={"supervised": True, "native_client": True}
                )
                monkeypatch.setattr(routing, "settings", native)
            else:
                pass
            session.failure = httpx.ReadTimeout("The change timed out")
            socket.send(text("work 这份表格", "original"))
            await until(lambda: socket.of("task"))
            session.steps.release()
            await until(lambda: session.acted == ["work"])
            socket.send(text("fail", "change"))
            await until(lambda: socket.ended() == ["change"])
            message = socket.of("error")[-1]["message"]
            assert "指令未能确认。原任务已暂停。" in message
            assert not is_native or message.endswith(
                "（模型响应超时，请稍后重试，或检查网络。）"
            )
            question = [
                event
                for event in socket.of("assistant_message")
                if event["kind"] == "question"
            ][-1]
            assert question["text"].startswith("原任务已暂停。是否继续？")
            assert session.gateway.paused_change

    asyncio.run(run())


@pytest.mark.parametrize("failure_words", ["fail", "badreply", "judge failure"])
@pytest.mark.parametrize(
    "resume_words", ["yes", "好的", "resume previous task", "继续原任务"]
)
def test_unconfirmed_change_pauses_until_explicit_resume(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_words: str,
    resume_words: str,
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            session.failure = httpx.ReadTimeout("The change timed out")
            gateway = session.gateway
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            old_task, old_executor = gateway.task, gateway.executor
            session.steps.release()
            await until(lambda: session.acted == ["work"])
            memory = gateway.memory.lines()
            socket.send(text(failure_words, "change"))
            await until(lambda: socket.ended() == ["change"])
            error = socket.of("error")[-1]
            assert error["request"] == "change" and not error["terminal"]
            assert "original task is paused" in error["message"]
            question = [
                event
                for event in socket.of("assistant_message")
                if event["kind"] == "question"
            ][-1]
            assert question["request"] == "original"
            assert question["resume"] is True
            assert "Would you like to resume" in question["text"]
            assert gateway.task is old_task and gateway.executor is old_executor
            assert gateway.memory.lines() == memory
            assert gateway.paused_change and not old_executor.may_act.is_set()
            assert not socket.of("stopped")
            session.steps.release()
            for words, request_id in (
                ("chat", "remark"),
                ("chatter", "second-remark"),
            ):
                socket.send(text(words, request_id))
                await until(lambda: request_id in socket.ended())
                assert gateway.task is old_task and gateway.paused_change
                assert not old_executor.may_act.is_set() and session.acted == ["work"]
            socket.send(text(resume_words, "resume"))
            await until(lambda: "resume" in socket.ended())
            await until(lambda: session.acted == ["work", "work"])
            assert not gateway.paused_change and gateway.executor is old_executor
            assert gateway.pending_question is None
            assert socket.of("question_answered")[-1]["id"] == question["id"]
            assert "original" not in socket.ended()

    asyncio.run(run())


def test_an_executor_ignored_change_keeps_the_original_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            owner, memory = gateway.executor, gateway.memory.lines()
            socket.send(text("chatter", "b"))
            await until(lambda: socket.ended() == ["b"])
            assert gateway.executor is owner and gateway.memory.lines() == memory
            assert not gateway.paused_change and not socket.of("stopped")
            assert [event["request"] for event in socket.of("task")] == ["a"]
            session.steps.release()
            await until(lambda: session.acted == ["work"])

    asyncio.run(run())


@pytest.mark.parametrize("next_words", ["open", "stop", "no", "不用了"])
def test_a_paused_task_can_be_replaced_or_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, next_words: str
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            socket.send(text("fail", "b"))
            await until(lambda: socket.ended() == ["b"])
            assert gateway.paused_change and gateway.executor is owner
            socket.send(text(next_words, "c"))
            await until(lambda: set(socket.ended()) == {"a", "b", "c"})
            assert owner.stopped.is_set() and not gateway.paused_change
            assert session.acted == (["open"] if next_words == "open" else [])
            assert len(socket.of("stopped")) == 1

    asyncio.run(run())


async def microphone_utterance(gateway: Gateway) -> None:
    for _ in range(3):
        await gateway.on_mic(array("h", [2000] * 1600).tobytes())
    for _ in range(7):
        await gateway.on_mic(bytes(3200))


@pytest.mark.parametrize("spoken", [False, True])
@pytest.mark.parametrize("plan_ready_first", [False, True])
def test_sound_without_words_preserves_the_same_change(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    spoken: bool,
    plan_ready_first: bool,
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            gateway.connect_early = AsyncMock()
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            memory = gateway.memory.lines()
            if spoken:
                gateway.transcribe = AsyncMock(return_value="slowchange")
                await microphone_utterance(gateway)
            else:
                socket.send(text("slowchange", "change"))
            await asyncio.wait_for(session.candidate_started.wait(), 2)
            candidate = gateway.pending_executor
            assert candidate is not None and gateway.memory.lines() == memory
            listening = asyncio.Event()
            recognized = asyncio.Event()

            async def transcribe(audio: bytes) -> str:
                listening.set()
                await recognized.wait()
                return ""

            gateway.transcribe = transcribe
            await microphone_utterance(gateway)
            await asyncio.wait_for(listening.wait(), 2)
            session.steps.release()
            if plan_ready_first:
                session.candidate_gate.set()
                await asyncio.sleep(0)
                gateway.set_composing(True)
                gateway.set_composing(False)
                await asyncio.sleep(0)
            else:
                pass
            assert not session.acted and not socket.ended()
            assert not owner.may_act.is_set() and gateway.memory.lines() == memory
            recognized.set()
            await until(lambda: socket.of("ignored"))
            if not plan_ready_first:
                await microphone_utterance(gateway)
                await until(lambda: len(socket.of("ignored")) == 2)
            else:
                pass
            session.candidate_gate.set()
            await until(lambda: socket.of("done"))
            assert gateway.executor is candidate and session.acted == ["slowchange"]
            assert [event["text"] for event in socket.of("task")] == [
                "work",
                "slowchange",
            ]
            assert all(event["reason"] == "no_speech" for event in socket.of("ignored"))
            assert not socket.of("assistant_message") and not socket.of("error")
            assert socket.of("done")[0].get("request") == (None if spoken else "change")
            assert gateway.memory.lines().count("  (interrupted: superseded)") == 1
            expected = ["original"] if spoken else ["change", "original"]
            await until(lambda: sorted(socket.ended()) == expected)

    asyncio.run(run())


@pytest.mark.parametrize("change", ["slowignore", "slowfailure"])
def test_change_finishes_while_a_sound_is_being_recognized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, change: str
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            gateway.connect_early = AsyncMock()
            gateway.transcribe = AsyncMock(return_value="")
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            owner, memory = gateway.executor, gateway.memory.lines()
            socket.send(text(change, "change"))
            await asyncio.wait_for(session.candidate_started.wait(), 2)
            await gateway.on_mic(array("h", [2000] * 1600).tobytes())
            session.candidate_gate.set()
            session.steps.release()
            await microphone_utterance(gateway)
            await until(lambda: "change" in socket.ended())
            assert gateway.executor is owner and gateway.memory.lines() == memory
            if change == "slowfailure":
                assert gateway.resume_question and not owner.may_act.is_set()
                assert socket.of("error")[-1]["request"] == "change"
                assert socket.of("assistant_message")[-1]["request"] == "original"
            else:
                await until(lambda: session.acted == ["work"])
                assert not gateway.resume_question and not socket.of("error")

    asyncio.run(run())


@pytest.mark.parametrize("words", ["停", "open", "recognition failure"])
def test_words_block_a_change_in_flight_and_a_failed_recognition_does_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, words: str
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            gateway.connect_early = AsyncMock()
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            socket.send(text("slowchange", "change"))
            await asyncio.wait_for(session.candidate_started.wait(), 2)
            if words == "recognition failure":
                gateway.transcribe = AsyncMock(side_effect=httpx.ReadTimeout("ASR"))
            else:
                gateway.transcribe = AsyncMock(return_value=words)
            await microphone_utterance(gateway)
            session.candidate_gate.set()
            session.steps.release()
            await until(lambda: "change" in socket.ended() and gateway.pending is None)
            assert gateway.pending_executor is None
            acted = {"open": ["open"], "recognition failure": ["slowchange"]}
            assert session.acted == acted.get(words, [])
            assert owner.stopped.is_set() and not gateway.resume_question

    asyncio.run(run())


@pytest.mark.parametrize("next_words", ["chat", "stop", "open"])
@pytest.mark.parametrize("change_words", ["slowchange", "route slowly"])
def test_new_input_during_unaccepted_change_cannot_release_the_old_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, next_words: str, change_words: str
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("work", "a"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            socket.send(text(change_words, "b"))
            if change_words == "slowchange":
                await asyncio.wait_for(session.candidate_started.wait(), 2)
                candidate = gateway.pending_executor
                assert candidate is not None
            else:
                await asyncio.wait_for(session.route_started.wait(), 2)
                candidate = None
            assert gateway.executor is owner
            socket.send(text(next_words, "c"))
            if next_words == "chat" and candidate is not None:
                await until(lambda: "c" in socket.ended())
                assert gateway.pending_executor is candidate
                assert socket.ended() == ["c"] and not socket.of("assistant_message")
                session.candidate_gate.set()
                await until(lambda: sorted(socket.ended()) == ["a", "b", "c"])
                assert gateway.executor is candidate and session.acted == ["slowchange"]
                return
            else:
                pass
            await until(lambda: "b" in socket.ended() and "c" in socket.ended())
            assert gateway.pending_executor is None
            if candidate is not None:
                assert candidate.stopped.is_set()
            else:
                pass
            if next_words == "chat":
                assert gateway.paused_change and gateway.executor is owner
                assert not owner.may_act.is_set() and "a" not in socket.ended()
                socket.send(text("resume previous task", "d"))
                await until(lambda: "d" in socket.ended())
                session.steps.release()
                await until(lambda: session.acted == ["work"])
            else:
                assert owner.stopped.is_set() and not gateway.paused_change
                assert session.acted == (["open"] if next_words == "open" else [])

    asyncio.run(run())


@pytest.mark.parametrize(
    "reply,resume,needs_judge",
    [
        ("yes", True, False),
        ("no", False, False),
        ("繼續", True, False),
        ("繼續原任務", True, False),
        ("繼續剛才的任務。", True, False),
        ("不繼續", False, False),
        ("continue", True, True),
        ("yeah", True, True),
        ("继续吧", True, True),
        ("繼續吧", True, True),
        ("leave it stopped", False, True),
    ],
)
def test_recovery_question_reply_is_bound_to_the_original_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reply: str,
    resume: bool,
    needs_judge: bool,
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            socket.send(text("fail", "change"))
            await until(lambda: "change" in socket.ended())
            question = [
                e for e in socket.of("assistant_message") if e["kind"] == "question"
            ][-1]
            assert question["request"] == "original"
            assert question["resume"] is True
            judge = AsyncMock(return_value="resume" if resume else "stop")
            patch_all(monkeypatch, "session", "judge_for_task", judge)
            session.steps.release()
            socket.send(
                {"type": "question_response", "id": question["id"] + 1, "text": "yes"}
            )
            await asyncio.sleep(0)
            assert not owner.may_act.is_set()
            socket.send(
                {"type": "question_response", "id": question["id"], "text": reply}
            )
            await until(lambda: socket.of("question_answered"))
            assert socket.of("question_answered")[-1]["request"] == "original"
            assert gateway.pending_question is None
            assert socket.of("question_answered")[-1]["text"] == reply
            if needs_judge:
                assert judge.await_args.kwargs["resume_question"]
                assert judge.await_args.args[3] == reply
            else:
                judge.assert_not_awaited()
            if resume:
                await until(lambda: session.acted == ["work"])
                assert "original" not in socket.ended()
            else:
                await until(lambda: "original" in socket.ended())
                assert session.acted == [] and owner.stopped.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("spoken", [False, True])
def test_ignored_remarks_do_not_repeat_the_resume_question(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spoken: bool
) -> None:
    """Each side remark used to display and speak the open resume question again."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            gateway.tts = AsyncMock()
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            socket.send(text("fail", "change"))
            await until(lambda: "change" in socket.ended())
            (question,) = socket.of("assistant_message")
            assert question["kind"] == "question"
            session.steps.release()

            judge = AsyncMock(return_value="ignore")
            patch_all(monkeypatch, "session", "judge_for_task", judge)
            gateway.connect_early = AsyncMock()
            remarks = ("thanks", "lunch was good", "nice weather", "see you later")
            for i, remark in enumerate(remarks, start=1):
                if spoken:
                    gateway.transcribe = AsyncMock(return_value=remark)
                    await microphone_utterance(gateway)
                else:
                    socket.send(text(remark, f"remark-{i}"))
                await until(
                    lambda: len(socket.of("ignored")) == i and gateway.pending is None
                )
            assert [event["text"] for event in socket.of("ignored")] == list(remarks)
            assert socket.of("assistant_message") == [question]
            gateway.tts.speak.assert_awaited_once_with(question["text"], "question")
            assert gateway.current_question_id() == question["id"] and not session.acted

            judge.return_value = "progress"
            socket.send(text("Any progress?", "progress"))
            await until(lambda: "progress" in socket.ended())
            assert socket.of("assistant_message")[-1]["kind"] == "progress"
            assert gateway.current_question_id() == question["id"] and not session.acted
            socket.send(text("yes", "resume"))
            await until(lambda: session.acted == ["work"])
            assert socket.of("question_answered")[-1]["id"] == question["id"]

    asyncio.run(run())


@pytest.mark.parametrize("spoken", [False, True])
def test_contextual_resume_waits_for_a_clear_reply(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spoken: bool
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            gateway.connect_early = AsyncMock()
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            socket.send(text("fail", "change"))
            await until(lambda: "change" in socket.ended())
            question = gateway.current_question_id()
            session.steps.release()
            judge = AsyncMock(side_effect=["change", "ignore", "resume"])
            patch_all(monkeypatch, "session", "judge_for_task", judge)
            socket.send({"type": "question_response", "id": question, "text": "retry"})
            await until(lambda: judge.await_count == 1 and gateway.pending is None)
            assert gateway.current_question_id() == question and not session.acted
            socket.send(text("maybe later", "unclear"))
            await until(lambda: "unclear" in socket.ended())
            assert gateway.current_question_id() == question and not session.acted
            if spoken:
                gateway.transcribe = AsyncMock(return_value="继续吧")
                await microphone_utterance(gateway)
            else:
                socket.send(text("continue", "resume"))
            await until(lambda: session.acted == ["work"])
            assert all(call.kwargs["resume_question"] for call in judge.await_args_list)
            assert socket.of("question_answered")[-1]["id"] == question
            assert gateway.pending_question is None and not gateway.paused_change

    asyncio.run(run())


@pytest.mark.parametrize("verdict", ["resume", "change", "stop"])
def test_a_finished_task_reports_its_end_only_after_the_reply_is_judged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verdict: str
) -> None:
    """A change said over the last step came after the end and was taken for a new task."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("finishing", "original"))
            await until(lambda: socket.of("task"))
            socket.send(text("fail", "change"))
            await until(lambda: "change" in socket.ended())

            async def judge(
                *request: object, resume_question: bool = False, **options: object
            ) -> str:
                assert resume_question
                session.route_started.set()
                await session.resume_route.wait()
                return verdict

            patch_all(monkeypatch, "session", "judge_for_task", judge)
            socket.send(text("yeah", "reply"))
            await asyncio.wait_for(session.route_started.wait(), 2)
            session.finish_original.set()
            await asyncio.sleep(0.05)
            assert "original" not in socket.ended()
            session.resume_route.set()
            await until(lambda: {"reply", "original"} <= set(socket.ended()))
            assert session.acted == (["yeah"] if verdict == "change" else [])
            assert bool(socket.of("stopped")) == (verdict != "resume")
            assert gateway.pending_question is None and not gateway.paused_change

    asyncio.run(run())


def test_original_completion_dismisses_recovery_question(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("finishing", "original"))
            await until(lambda: socket.of("task"))
            socket.send(text("fail", "change"))
            await until(lambda: "change" in socket.ended())
            question = [
                e for e in socket.of("assistant_message") if e["kind"] == "question"
            ][-1]
            assert question["request"] == "original"
            assert question["resume"] is True
            session.finish_original.set()
            await until(lambda: "original" in socket.ended())
            assert gateway.pending_question is None
            socket.send(
                {"type": "question_response", "id": question["id"], "text": "yes"}
            )
            socket.send(text("open", "next"))
            await until(lambda: "next" in socket.ended())
            assert session.acted == ["open"]

    asyncio.run(run())


def test_side_talk_does_not_restart_a_task_whose_change_is_planned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            socket.send(text("slowchange", "change"))
            await asyncio.wait_for(session.candidate_started.wait(), 2)
            candidate = gateway.pending_executor
            await gateway.on_mic(array("h", [2000] * 1600).tobytes())
            judge = AsyncMock(return_value="ignore")
            monkeypatch.setattr(first_words, "judge_for_task", judge)
            await gateway.first_words.seam.hear("你晚上吃什么", False)
            assert not owner.may_act.is_set()
            gateway.release()
            assert not owner.may_act.is_set() and candidate.may_act.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("spoken_change", [True, False])
@pytest.mark.parametrize("verdict", ["ignore", "progress", "other", "change"])
def test_remark_while_planning_keeps_the_correction_until_the_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spoken_change: bool, verdict: str
) -> None:
    """New speech dropped the correction before the judge could hear either instruction."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            gateway.connect_early = AsyncMock()
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            memory = gateway.memory.lines()
            if spoken_change:
                gateway.transcribe = AsyncMock(return_value="slowchange")
                await microphone_utterance(gateway)
            else:
                socket.send(text("slowchange", "change"))
            await asyncio.wait_for(session.candidate_started.wait(), 2)
            candidate = gateway.pending_executor
            judging, decided = asyncio.Event(), asyncio.Event()
            contexts: list[list[str]] = []

            async def judge(
                http, url, model, words, instructions, *context, **options
            ) -> str:
                contexts.append(list(instructions))
                judging.set()
                await decided.wait()
                return verdict

            patch_all(monkeypatch, "session", "judge_for_task", judge)
            gateway.transcribe = AsyncMock(
                return_value="open" if verdict == "change" else "thanks"
            )
            await microphone_utterance(gateway)
            await asyncio.wait_for(judging.wait(), 2)
            session.candidate_gate.set()
            session.steps.release()
            await asyncio.sleep(0)
            assert not session.acted and not socket.ended()
            assert gateway.executor is owner and gateway.memory.lines() == memory
            assert contexts == [["work", "slowchange"]]
            assert not candidate.stopped.is_set()
            decided.set()
            await until(lambda: socket.of("done"))
            if verdict == "change":
                assert session.acted == ["open"] and candidate.stopped.is_set()
                assert gateway.task_words == ["work", "slowchange", "open"]
            else:
                assert gateway.executor is candidate and session.acted == ["slowchange"]
                assert gateway.task_words == ["work", "slowchange"]
                assert socket.of("done")[0].get("request") == (
                    None if spoken_change else "change"
                )
            assert not any(
                event.get("kind") == "question"
                for event in socket.of("assistant_message")
            )
            assert not any(
                event.get("reason") == "interrupted_by_speech"
                for event in socket.of("ignored")
            )
            assert not gateway.paused_change and not socket.of("error")

    asyncio.run(run())


def test_a_cough_during_judgment_leaves_the_verdict_and_the_task_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The cough used to cancel the verdict, and the cancelled verdict paused the task."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            gateway.connect_early = AsyncMock()
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            gateway.transcribe = AsyncMock(return_value="route slowly")
            await microphone_utterance(gateway)
            await asyncio.wait_for(session.route_started.wait(), 2)
            verdict = gateway.pending
            gateway.transcribe = AsyncMock(return_value="")
            await microphone_utterance(gateway)
            assert gateway.pending is verdict and not verdict.done()
            assert len(gateway.heard) == 1
            assert not gateway.paused_change and not gateway.resume_question
            session.steps.release()
            await until(lambda: session.acted == ["work"])
            assert not socket.ended() and not socket.of("assistant_message")

    asyncio.run(run())


def test_executor_ignore_during_planning_keeps_the_pending_correction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The judge heard a change, but the executor found the latest remark irrelevant."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            socket.send(text("slowchange", "change"))
            await asyncio.wait_for(session.candidate_started.wait(), 2)
            socket.send(text("chatter", "remark"))
            await until(lambda: "remark" in socket.ended())
            assert socket.of("ignored")[-1]["request"] == "remark"
            assert not owner.may_act.is_set() and not gateway.resume_question
            session.steps.release()
            session.candidate_gate.set()
            await until(lambda: socket.of("done"))
            assert session.acted == ["slowchange"]
            assert socket.of("done")[0]["request"] == "change"
            assert gateway.task_words == ["work", "slowchange"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "lost_input", ["speech", "text during planning", "original done"]
)
def test_typed_remark_cannot_release_a_task_after_an_unjudged_instruction_is_lost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lost_input: str
) -> None:
    """A typed remark cannot carry interrupted speech or a correction to a pending plan."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            original = "finishing" if lost_input == "original done" else "work"
            socket.send(text(original, "original"))
            await until(lambda: socket.of("task"))
            owner = gateway.executor
            if lost_input == "speech":
                gateway.connect_early = AsyncMock()
                gateway.transcribe = AsyncMock(return_value="route slowly")
                await microphone_utterance(gateway)
            else:
                socket.send(text("slowchange", "change"))
                await asyncio.wait_for(session.candidate_started.wait(), 2)
                socket.send(text("route slowly", "revision"))
            await asyncio.wait_for(session.route_started.wait(), 2)
            if lost_input == "original done":
                session.finish_original.set()
            else:
                pass
            socket.send(text("chat", "remark"))
            await until(lambda: "remark" in socket.ended())
            if lost_input == "original done":
                await until(lambda: "original" in socket.ended())
                session.candidate_gate.set()
                await until(lambda: "change" in socket.ended())
                assert not session.acted and not gateway.resume_question
                return
            else:
                pass
            assert gateway.resume_question and not owner.may_act.is_set()
            question = [
                e for e in socket.of("assistant_message") if e["kind"] == "question"
            ][-1]
            assert question["request"] == "original"
            assert question["resume"] is True
            session.steps.release()
            session.candidate_gate.set()
            socket.send(
                {"type": "question_response", "id": question["id"], "text": "no"}
            )
            await until(lambda: "original" in socket.ended())
            assert owner.stopped.is_set() and not session.acted

    asyncio.run(run())


def test_stop_waits_for_every_unadopted_correction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))
            plans = []
            for i in range(6):
                session.candidate_started.clear()
                socket.send(text(f"slowchange {i}", f"change-{i}"))
                await asyncio.wait_for(session.candidate_started.wait(), 2)
                plans.append((gateway.pending, gateway.pending_executor))
            await gateway.stop("button")
            assert all(task.done() and agent.stopped.is_set() for task, agent in plans)
            await until(lambda: len(socket.ended()) == 7)
            assert len(set(socket.ended())) == 7 and not session.acted

    asyncio.run(run())


def test_interrupted_change_cannot_release_a_task_during_router_warmup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("work", "original"))
            await until(lambda: socket.of("task"))

            async def model_answered(model: str) -> None:
                if model == "router" and not session.route_started.is_set():
                    session.route_started.set()
                    await session.resume_route.wait()
                else:
                    pass

            monkeypatch.setattr(gateway, "model_answered", model_answered)
            socket.send(text("open", "change"))
            await asyncio.wait_for(session.route_started.wait(), 2)
            socket.send(text("chat", "remark"))
            await until(lambda: "remark" in socket.ended())
            assert gateway.resume_question and not gateway.executor.may_act.is_set()
            assert not session.acted

    asyncio.run(run())


def test_accepting_an_offer_runs_in_the_same_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Saying yes in the same conversation still executes its open offer."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            await until(lambda: socket.of("ready"))
            gateway.conversation = "one"
            gateway.offer = (OPEN_REQUEST, time.monotonic() + 60)

            socket.send(spoken("yes", "same", "one"))
            await until(lambda: "same" in socket.ended())
            assert session.acted == ["open"]
            assert gateway.offer is None

    asyncio.run(run())


def test_switching_conversations_clears_open_offer_and_waiting_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Deferred requests from one conversation must not be offered or accepted in another."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway

            async def judge(
                http: httpx.AsyncClient,
                url: str,
                model: str,
                words: str,
                *context: object,
                **options: object,
            ) -> str:
                return "other"

            patch_all(monkeypatch, "session", "judge_for_task", judge)

            socket.send(spoken("work", "a", "one"))
            await until(lambda: gateway.task is not None)
            socket.send(spoken("open", "b", "one"))
            await until(lambda: list(gateway.waiting) == [OPEN_REQUEST])
            socket.send(spoken("check", "c", "one"))
            await until(lambda: list(gateway.waiting) == [OPEN_REQUEST, CHECK_REQUEST])

            assert gateway.task is not None
            session.steps.release()
            await until(lambda: session.acted == ["work"])
            await gateway.on_executor_event(
                {"type": "done", "status": "completed", "answer": "done work"}
            )
            assert gateway.offer is not None and gateway.offer[0] == OPEN_REQUEST
            assert list(gateway.waiting) == [CHECK_REQUEST]
            gateway.task.cancel()
            await asyncio.gather(gateway.task, return_exceptions=True)
            gateway.task = None

            socket.send(spoken("yes", "d", "two"))
            await until(lambda: "d" in socket.ended())
            assert "open" not in session.acted
            assert gateway.offer is None
            assert list(gateway.waiting) == []
            done_answers = [
                event["answer"]
                for event in socket.of("done")
                if event.get("request") == "d"
            ]
            assert done_answers and all("check" not in ans for ans in done_answers)

    asyncio.run(run())


def test_disconnect_clears_open_offer_and_waiting_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When the last browser client disconnects, the next client cannot accept its open offer."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            await until(lambda: socket.of("ready"))
            gateway.offer = (OPEN_REQUEST, time.monotonic() + 60)
            gateway.speech_offer = gateway.offer
            gateway.waiting.append(CHECK_REQUEST)

            socket.leave()
            await until(lambda: not gateway.clients)
            assert gateway.offer is None
            assert gateway.speech_offer is None
            assert list(gateway.waiting) == []

            other = Socket()
            serving = asyncio.create_task(server.client_socket(other))
            try:
                await until(lambda: other.of("ready"))
                other.send(text("yes", "next"))
                await until(lambda: "next" in other.ended())
                assert "open" not in session.acted
                done_answers = [event["answer"] for event in other.of("done")]
                assert done_answers and all("check" not in ans for ans in done_answers)
            finally:
                other.leave()
                await asyncio.wait_for(serving, timeout=2)

    asyncio.run(run())


@pytest.mark.parametrize("finish_task_before_judge", [False, True])
def test_disconnect_during_deferred_route_does_not_repopulate_waiting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    finish_task_before_judge: bool,
) -> None:
    """An in-flight judge_for_task returning 'other' after disconnect must not leak into waiting."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            judge_entered = asyncio.Event()
            release_judge = asyncio.Event()

            async def slow_judge(
                http: httpx.AsyncClient,
                url: str,
                model: str,
                words: str,
                *context: object,
                **options: object,
            ) -> str:
                judge_entered.set()
                await release_judge.wait()
                return "other"

            patch_all(monkeypatch, "session", "judge_for_task", slow_judge)

            socket.send(text("work"))
            await until(lambda: gateway.task is not None)
            socket.send(text("open"))
            await asyncio.wait_for(judge_entered.wait(), timeout=2)

            socket.leave()
            await until(lambda: not gateway.clients)
            if finish_task_before_judge and gateway.task is not None:
                gateway.task.cancel()
                await asyncio.gather(gateway.task, return_exceptions=True)
                gateway.task = None
            else:
                pass

            release_judge.set()
            await until(lambda: gateway.pending is None)
            assert list(gateway.waiting) == []
            assert gateway.offer is None
            assert "open" not in session.acted

            other = Socket()
            serving = asyncio.create_task(server.client_socket(other))
            try:
                await until(lambda: other.of("ready"))
                other.send(text("yes", "after"))
                await until(lambda: "after" in other.ended())
                assert "open" not in session.acted
            finally:
                other.leave()
                await asyncio.wait_for(serving, timeout=2)

    asyncio.run(run())


def test_queued_deferred_request_before_immediate_disconnect_never_enters_waiting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A deferred request queued right before disconnect in the same turn must not repopulate waiting."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway

            async def judge(
                http: httpx.AsyncClient,
                url: str,
                model: str,
                words: str,
                *context: object,
                **options: object,
            ) -> str:
                return "other"

            patch_all(monkeypatch, "session", "judge_for_task", judge)

            socket.send(text("work"))
            await until(lambda: gateway.task is not None)
            socket.send(text("open"))
            socket.leave()
            await until(lambda: not gateway.clients)
            await until(lambda: gateway.pending is None)
            assert list(gateway.waiting) == []
            assert gateway.offer is None
            assert "open" not in session.acted

    asyncio.run(run())


def test_disconnect_during_fallback_or_offer_route_does_not_execute_deferred_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Disconnecting while routing an accepted offer cancels execution."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            await until(lambda: socket.of("ready"))
            gateway.offer = (
                WaitingRequest("route slowly", from_text=True),
                time.monotonic() + 60,
            )
            socket.send(text("yes"))
            await until(lambda: socket.of("phase"))
            socket.leave()
            await until(lambda: not gateway.clients)
            session.resume_route.set()
            await until(lambda: gateway.pending is None)
            assert gateway.task is None
            assert session.acted == []

    asyncio.run(run())


def test_disconnect_after_fallback_route_before_dispatch_does_not_execute_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Disconnecting during transcript commit after post-task fallback routing drops execution."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            judge_entered = asyncio.Event()
            release_judge = asyncio.Event()
            commit_entered = asyncio.Event()
            release_commit = asyncio.Event()

            async def slow_judge(
                http: httpx.AsyncClient,
                url: str,
                model: str,
                words: str,
                *context: object,
                **options: object,
            ) -> str:
                judge_entered.set()
                await release_judge.wait()
                return "other"

            original_commit = gateway.commit_transcript

            async def slow_commit(words: str, partial: bool) -> None:
                if words == "open":
                    commit_entered.set()
                    await release_commit.wait()
                else:
                    pass
                await original_commit(words, partial)

            patch_all(monkeypatch, "session", "judge_for_task", slow_judge)
            monkeypatch.setattr(gateway, "commit_transcript", slow_commit)

            socket.send(text("work"))
            await until(lambda: gateway.task is not None)
            socket.send(text("open"))
            await asyncio.wait_for(judge_entered.wait(), timeout=2)
            assert gateway.task is not None
            gateway.task.cancel()
            await asyncio.gather(gateway.task, return_exceptions=True)
            gateway.task = None
            release_judge.set()
            await asyncio.wait_for(commit_entered.wait(), timeout=2)

            socket.leave()
            await until(lambda: not gateway.clients)
            release_commit.set()
            await until(lambda: gateway.pending is None)
            assert gateway.task is None
            assert "open" not in session.acted
            assert gateway.memory.lines() == []

    asyncio.run(run())


def test_pending_stop_still_stops_original_task_after_disconnect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A pending stop verdict for a running task still cancels that task after disconnect."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            judge_entered = asyncio.Event()
            release_judge = asyncio.Event()

            async def slow_stop_judge(
                http: httpx.AsyncClient,
                url: str,
                model: str,
                words: str,
                *context: object,
                **options: object,
            ) -> str:
                judge_entered.set()
                await release_judge.wait()
                return "stop"

            patch_all(monkeypatch, "session", "judge_for_task", slow_stop_judge)

            socket.send(text("work"))
            await until(lambda: gateway.task is not None)
            original_task = gateway.task
            socket.send(text("never mind"))
            await asyncio.wait_for(judge_entered.wait(), timeout=2)

            socket.leave()
            await until(lambda: not gateway.clients)
            release_judge.set()
            await until(lambda: gateway.pending is None and gateway.task is None)
            assert original_task is not None and original_task.done()
            session.steps.release()
            await asyncio.sleep(0.02)
            assert session.acted == []

    asyncio.run(run())


def test_words_that_are_over_stop_the_task_at_disconnect_though_more_are_being_said(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finished words that waited for their verdict were dropped when new words had begun, and the task went on."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            judge_entered = asyncio.Event()

            async def slow_judge(http, url, model, words, *context, **options) -> str:
                judge_entered.set()
                await asyncio.Event().wait()

            patch_all(monkeypatch, "session", "judge_for_task", slow_judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.transcribe = AsyncMock(return_value="never mind")
            socket.send(text("work"))
            await until(lambda: gateway.task is not None)
            original_task = gateway.task
            loud = array("h", [2000] * 1600).tobytes()
            for chunk in [loud] * 5 + [bytes(3200)] * 8:
                await gateway.on_mic(chunk)
            await asyncio.wait_for(judge_entered.wait(), timeout=2)
            await gateway.on_mic(loud)
            assert gateway.speech

            socket.leave()
            await until(lambda: not gateway.clients)
            await until(lambda: gateway.task is None)
            assert original_task is not None and original_task.done()
            session.steps.release()
            await asyncio.sleep(0.02)
            assert session.acted == []

    asyncio.run(run())


def test_words_that_wait_for_their_turn_are_not_read_on_after_the_last_client_left(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Their transcript, read ahead, came back to the next client's task and took the hold of its "stop" away."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            judge_entered = asyncio.Event()
            reading, dropped = asyncio.Event(), asyncio.Event()

            async def slow_judge(http, url, model, words, *context, **options) -> str:
                judge_entered.set()
                await asyncio.Event().wait()

            async def transcribe(audio: bytes, **options: str) -> str:
                if options or not judge_entered.is_set():
                    return "never mind"
                else:
                    reading.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        dropped.set()

            patch_all(monkeypatch, "session", "judge_for_task", slow_judge)
            monkeypatch.setattr(
                first_words, "judge_for_task", AsyncMock(return_value="ignore")
            )
            gateway.transcribe = transcribe
            socket.send(text("work"))
            await until(lambda: gateway.task is not None)
            loud = array("h", [2000] * 1600).tobytes()
            for _ in range(2):
                for chunk in [loud] * 5 + [bytes(3200)] * 8:
                    await gateway.on_mic(chunk)
                await asyncio.wait_for(judge_entered.wait(), timeout=2)
            await asyncio.wait_for(reading.wait(), timeout=2)
            [part] = gateway.heard

            socket.leave()
            await until(lambda: not gateway.clients)
            await until(lambda: gateway.task is None)
            await asyncio.wait_for(dropped.wait(), timeout=2)
            assert part.ahead is None and part.ahead_check is None

    asyncio.run(run())


def test_reconnected_client_waiting_request_is_offered_when_surviving_task_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Requests queued by a reconnected client are still offered if a surviving task fails."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway

            async def judge(
                http: httpx.AsyncClient,
                url: str,
                model: str,
                words: str,
                *context: object,
                **options: object,
            ) -> str:
                return "other"

            fail_gate = asyncio.Event()
            original_run = session.run

            async def failing_work(agent: Executor, task: str) -> None:
                if 'now says: "work' in task:
                    await fail_gate.wait()
                    raise RuntimeError("task failed")
                else:
                    await original_run(agent, task)

            patch_all(monkeypatch, "session", "judge_for_task", judge)
            session.run = failing_work

            socket.send(text("work"))
            await until(lambda: gateway.task is not None)
            socket.leave()
            await until(lambda: not gateway.clients)

            other = Socket()
            serving = asyncio.create_task(server.client_socket(other))
            try:
                await until(lambda: other.of("ready"))
                other.send(text("open"))
                await until(lambda: list(gateway.waiting) == [OPEN_REQUEST])
                fail_gate.set()
                await until(lambda: other.of("error"))
                assert gateway.offer is not None and gateway.offer[0] == OPEN_REQUEST
                assert "open" in other.of("error")[0]["message"]
            finally:
                fail_gate.set()
                other.leave()
                await asyncio.wait_for(serving, timeout=2)

    asyncio.run(run())


@pytest.mark.parametrize("with_pending_route", [False, True])
def test_superseded_conversation_switch_keeps_current_offer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    with_pending_route: bool,
) -> None:
    """An aborted open_conversation must not wipe the current conversation's offer."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            await until(lambda: socket.of("ready"))
            gateway.conversation = "one"
            gateway.offer = (OPEN_REQUEST, time.monotonic() + 60)
            gateway.waiting.append(CHECK_REQUEST)

            pause_entered = asyncio.Event()
            release_pause = asyncio.Event()
            if with_pending_route:
                gateway.pending = asyncio.create_task(asyncio.sleep(10))
                original_stop = gateway.stop

                async def slow_stop(reason: str, since: float | None = None) -> None:
                    await original_stop(reason, since)
                    pause_entered.set()
                    await release_pause.wait()

                monkeypatch.setattr(gateway, "stop", slow_stop)
            else:
                gateway.tts = AsyncMock()

                async def slow_cancel(reason: str, **options: bool) -> None:
                    pause_entered.set()
                    await release_pause.wait()

                gateway.tts.cancel.side_effect = slow_cancel

            switching = asyncio.create_task(
                gateway.open_conversation("two", client=socket)
            )
            await asyncio.wait_for(pause_entered.wait(), timeout=2)
            gateway.input_generation += 1
            release_pause.set()
            assert await switching is False
            assert gateway.conversation == "one"
            assert gateway.offer is not None and gateway.offer[0] == OPEN_REQUEST
            assert list(gateway.waiting) == [CHECK_REQUEST]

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


@pytest.mark.parametrize(
    ("transcript", "status", "on"),
    [
        ("结束听写。", "completed", False),
        ("下一句。", "completed", True),
        ("下一句。结束听写。", "completed", False),
        ("", "failed", True),
        ("停。", "cancelled", False),
    ],
)
def test_browser_dictation_turn_settles_after_the_mode_change(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transcript: str,
    status: str,
    on: bool,
) -> None:
    """A draft submitted during recognition could cancel the spoken end of dictation."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            socket.send(text("开始听写", "a"))
            await until(lambda: "a" in socket.ended())
            release = asyncio.Event()

            async def transcribe(request: httpx.Request) -> httpx.Response:
                if request.method == "GET":
                    return httpx.Response(200, json={"data": []})
                assert request.url.path.endswith("/audio/transcriptions")
                await release.wait()
                return httpx.Response(200, json={"text": transcript})

            await gateway.http.aclose()
            gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(transcribe))
            monkeypatch.setattr(
                Executor, "focused_field_limits", AsyncMock(return_value=[True])
            )
            monkeypatch.setattr(Executor, "check_text_length", AsyncMock())
            monkeypatch.setattr(Executor, "enter_text", AsyncMock())
            for level in [4000] * 3 + [0] * 5:
                await gateway.on_mic(chunk(level))
            await until(lambda: socket.of("speech_stopped"))
            turn = socket.of("speech_stopped")[-1]["dictation_turn"]
            joining = Socket()
            serving = asyncio.create_task(server.client_socket(joining))
            try:
                await until(lambda: joining.of("dictation"))
                assert joining.of("dictation")[0]["on"]
                assert joining.of("dictation")[0]["dictation_turn"] == turn
                release.set()
                await until(
                    lambda: joining.of("dictation_resolved")
                    and socket.of("dictation_resolved")
                )
                for client in (socket, joining):
                    [event] = client.of("dictation_resolved")
                    assert event["dictation_turn"] == turn
                    assert event["status"] == status
                    assert client.of("dictation")[-1]["on"] is on
                    assert client.events.index(
                        client.of("dictation")[-1]
                    ) < client.events.index(event)
            finally:
                joining.leave()
                await serving

    asyncio.run(run())


def test_mute_cancels_the_draft_release_before_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Muting during an editor write must keep that write but never release the next draft."""

    async def run() -> None:
        async with connected(monkeypatch, tmp_path) as (session, socket):
            gateway = session.gateway
            gateway.start_connecting = Mock()
            gateway.transcribe = AsyncMock(return_value="第一句。")
            socket.send(text("开始听写", "a"))
            await until(lambda: "a" in socket.ended())
            writing, finish = asyncio.Event(), asyncio.Event()
            written = []

            async def type_text(words: str) -> None:
                writing.set()
                await finish.wait()
                written.append(words)

            gateway.tabs.page.keyboard.type = type_text
            monkeypatch.setattr(
                Executor, "focused_field_limits", AsyncMock(return_value=[True])
            )
            monkeypatch.setattr(
                Executor, "check_text_length", AsyncMock(return_value=None)
            )
            for level in [4000] * 3 + [0] * 5:
                await gateway.on_mic(chunk(level))
            await asyncio.wait_for(writing.wait(), timeout=2)
            discard = gateway.discard_speech

            async def cleanup(*, is_recognizing_discarded: bool) -> None:
                finish.set()
                await until(lambda: socket.of("dictation_resolved"))
                await discard(is_recognizing_discarded=is_recognizing_discarded)

            gateway.discard_speech = cleanup
            await gateway.receive_mic_state({"active": False})
            assert written == ["第一句。"]
            [result] = socket.of("dictation_resolved")
            assert result["status"] == "cancelled"

    asyncio.run(run())


def test_a_cancelled_draft_keeps_its_turn_after_ended(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        async with model_servers(monkeypatch, tmp_path) as (gateway, listener, _):
            started = asyncio.Event()

            async def handle(request: httpx.Request) -> httpx.Response:
                started.set()
                await asyncio.Event().wait()

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handle)
            ) as client:
                REQUEST_ID.set("a")
                start_turn(gateway.broadcast, "a")
                prefill = FramePrefill("http://localhost/v1", client, gateway.broadcast)
                prefill.busy = AsyncMock(return_value=False)
                prefill.warm({"model": "local", "messages": []})
                writer = next(iter(prefill.inflight.values()))
                await asyncio.wait_for(started.wait(), timeout=2)
                await gateway.broadcast({"type": "ended", "request": "a"})
                REQUEST_ID.set("b")
                start_turn(gateway.broadcast, "b")
                prefill.close()
                await asyncio.wait_for(asyncio.wait([writer]), timeout=2)
            assert writer.cancelled()
            [call] = listener.calls().values()
            assert (call["turn"], call["kind"]) == ("a", "draft")
            assert "request" not in call

    asyncio.run(run())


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
                "route",
            ] * 2
            turns = [calls[call_id]["turn"] for call_id in sent_ids]
            assert len(set(turns[:3])) == len(set(turns[3:])) == 1
            assert turns[0] != turns[3]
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
            # The router ignores the words, and a second call asks whether they are for SGLive itself.
            calls = list(listener.calls().values())
            assert [(call["turn"], call["kind"]) for call in calls] == [
                ("voxt-7", "route")
            ] * 2
            assert [call["id"] for call in calls] == sent_ids

    asyncio.run(run())


def test_router_http_error_is_not_a_model_reply() -> None:
    """A rate limit was logged as a returned route with a time to first text."""
    events: list[dict] = []

    async def emit(event: dict) -> None:
        events.append(event)

    async def run() -> None:
        start_turn(emit, "voxt-7")
        transport = httpx.MockTransport(lambda _: httpx.Response(429))
        async with httpx.AsyncClient(transport=transport) as http:
            with pytest.raises(httpx.HTTPStatusError):
                await route_request(
                    http, "http://model/v1", "model", "look at this", [], "", ""
                )

    asyncio.run(run())
    [call] = events
    assert call["turn"] == "voxt-7" and call["kind"] == "route"
    assert call["outcome"] == "raised" and call["first_text_ms"] is None


@pytest.mark.parametrize(
    ("body", "outcome"),
    [
        ("return", "returned"),
        ("raise", "raised"),
        ("cancel", "cancelled"),
        ("leave", "cancelled"),
    ],
)
def test_a_model_call_records_how_it_ended(body: str, outcome: str) -> None:
    """Only a call that returned was answered, so only its times bound the server's work."""
    events: list[dict] = []

    async def emit(event: dict) -> None:
        events.append(event)

    async def call() -> None:
        start_turn(emit, "turn-a")
        async with model_call("asr"):
            if body == "raise":
                raise httpx.ConnectError("refused")
            elif body == "cancel":
                await asyncio.Event().wait()
            else:
                pass

    async def actions() -> AsyncIterator[str]:
        """A step streams its actions from inside its call."""
        start_turn(emit, "turn-a")
        async with model_call("step"):
            yield "unreadable"
            yield "click"

    async def run() -> None:
        if body == "leave":
            # The gateway stops reading after an action it cannot use.
            stream = actions()
            await anext(stream)
            await stream.aclose()
            return
        else:
            pass
        task = asyncio.create_task(call())
        await asyncio.sleep(0)
        if body == "cancel":
            task.cancel()
        else:
            pass
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    [event] = events
    assert event["outcome"] == outcome


def test_decision_requests_use_their_own_credentials_and_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.executor.requests import REASONING_TOKENS, RequestOptions
    from gateway.router import judge_for_task

    monkeypatch.setenv("EXECUTOR_API_KEY", "router-secret")
    monkeypatch.setenv("DECISION_API_KEY", "decision-secret")
    monkeypatch.setattr(
        config, "request_shape", config.RequestShape(extra_body={"router_only": True})
    )
    shape = config.RequestShape(
        max_tokens_field="max_completion_tokens",
        extra_body={"thinking": {"type": "disabled"}, "decision_only": 1},
    )
    options = RequestOptions("DECISION_API_KEY", shape)
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                str(request.url),
                request.headers.get("authorization"),
                json.loads(request.content),
            )
        )
        if len(seen) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "ignore"}}]
            },
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            await judge_for_task(
                http,
                "http://127.0.0.1:28910/v1",
                "Kimi-K3",
                "First sentence. Second sentence.",
                ["task"],
                [],
                "screen",
                "",
                request_options=options,
            )
            await judge_for_task(
                http,
                "http://router/v1",
                "router-model",
                "hello",
                ["task"],
                [],
                "screen",
                "",
            )
            await judge_for_task(
                http,
                "http://127.0.0.1:28910/v1",
                "Qwen3",
                "resume",
                ["task"],
                [],
                "screen",
                "",
                resume_question=True,
                request_options=RequestOptions("DECISION_API_KEY", None),
            )
            await judge_for_task(
                http,
                "http://127.0.0.1:28910/v1",
                "Qwen3",
                "resume",
                ["task"],
                [],
                "screen",
                "",
                "high",
                resume_question=True,
                request_options=RequestOptions("DECISION_API_KEY", None),
            )

    asyncio.run(run())
    assert len(seen) == 7
    for url, key, body in seen[:4]:
        assert (
            url == "http://127.0.0.1:28910/v1/chat/completions"
            and key == "Bearer decision-secret"
        )
        assert body["model"] == "Kimi-K3" and body["decision_only"] == 1
        assert "router_only" not in body and "thinking" not in body
        assert (
            body["reasoning_effort"] == "low"
            and body["max_completion_tokens"] == 300 + REASONING_TOKENS
        )
    assert sum(body == seen[0][2] for _, _, body in seen[:4]) == 2
    assert (
        seen[4][0] == "http://router/v1/chat/completions"
        and seen[4][1] == "Bearer router-secret"
    )
    assert seen[4][2]["router_only"] is True and "decision_only" not in seen[4][2]

    url, key, body = seen[5]
    assert (
        url == "http://127.0.0.1:28910/v1/chat/completions"
        and key == "Bearer decision-secret"
    )
    assert body["model"] == "Qwen3" and body["max_tokens"] == 300
    assert body["rid"].startswith("gateway-route-")
    assert (
        "router_only" not in body
        and body["chat_template_kwargs"] == {"enable_thinking": False}
        and "reasoning_effort" not in body
    )
    explicit = seen[6][2]
    assert explicit["reasoning_effort"] == "high"
    assert explicit["max_tokens"] == 300 + REASONING_TOKENS
    assert "chat_template_kwargs" not in explicit


def test_decision_question_parallel_readings_share_request_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.executor.requests import RequestOptions
    from gateway.router import judge_for_task

    monkeypatch.setenv("EXECUTOR_API_KEY", "router-secret")
    monkeypatch.setenv("DECISION_API_KEY", "decision-secret")
    monkeypatch.setattr(
        config, "request_shape", config.RequestShape(extra_body={"router_only": True})
    )
    shape = config.RequestShape(
        max_tokens_field="max_completion_tokens", extra_body={"decision_only": True}
    )
    options = RequestOptions("DECISION_API_KEY", shape)
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((str(request.url), request.headers.get("authorization"), body))
        is_addressee = "The agent asked:" in body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "agent" if is_addressee else "change"},
                    }
                ]
            },
        )

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            return await judge_for_task(
                http,
                "http://127.0.0.1:28910/v1",
                "Qwen3",
                "blue",
                ["task"],
                [],
                "screen",
                "",
                asked="Which color?",
                to_agent=True,
                request_options=options,
            )

    assert asyncio.run(run()) == "change"
    assert len(seen) == 2
    assert any(
        "The agent asked:" in body["messages"][-1]["content"] for _, _, body in seen
    )
    for url, key, body in seen:
        assert (
            url == "http://127.0.0.1:28910/v1/chat/completions"
            and key == "Bearer decision-secret"
        )
        assert body["model"] == "Qwen3" and body["decision_only"] is True
        assert body["max_completion_tokens"] == 300
        assert (
            "router_only" not in body
            and "reasoning_effort" not in body
            and "rid" not in body
        )
