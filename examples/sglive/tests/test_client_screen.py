"""The gateway with --client-screen, whose client reads and operates the screen."""

from __future__ import annotations

import asyncio
import base64
import functools
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import websockets
from gateway import remote, router
from gateway.executor import actions, browser, checks, executor, model, tabs
from gateway.executor.tabs import Tabs
from PIL import Image
from playwright.async_api import Error as PlaywrightError

FOLDER = Path(__file__).resolve().parents[1]
RECORDINGS = sorted(
    (FOLDER.parents[1] / "Voxt/internal/sglive/testdata").glob("calls_*.txt")
)
# Port 9 refuses connections.
NOWHERE = "http://127.0.0.1:9/v1"
# They differ from run to run.
VOLATILE = ("t", "exec_ms", "model_ms", "gateway_ms", "summary", "action_id", "call_id")


@contextmanager
def running_gateway(folder: Path, model: str) -> Iterator[str]:
    """A real gateway whose router and executor ask model."""
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    options = ["--client-screen", "--port", str(port)]
    options += ["--executor-base-url", model, "--asr-base-url", NOWHERE]
    log = folder / "log.txt"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "gateway", *options],
            cwd=FOLDER,
            env=os.environ | {"PYTHONUTF8": "1"},
            stdout=output,
            stderr=output,
        )
        try:
            started = time.monotonic()
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), 1).close()
                    break
                except OSError:
                    assert process.poll() is None, log.read_text("utf-8")
                    assert time.monotonic() - started < 60, log.read_text("utf-8")
                    time.sleep(0.1)
            yield f"ws://127.0.0.1:{port}/ws"
        finally:
            process.terminate()
            process.wait(10)


@pytest.fixture(scope="module")
def address(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """No model answers this gateway, and dictation needs none."""
    with running_gateway(tmp_path_factory.mktemp("gateway"), NOWHERE) as url:
        yield url


class Client:
    """A small stand-in for Voxt."""

    def __init__(self, connection: websockets.ClientConnection) -> None:
        self.connection = connection

    async def send(self, **message: str | bool | dict | None) -> None:
        await self.connection.send(json.dumps(message))

    async def receive(self) -> dict:
        """The next event that is about a request."""
        while True:
            event = json.loads(await asyncio.wait_for(self.connection.recv(), 10))
            if event["type"] not in ("session_state", "mic_state"):
                return event

    async def until(self, kind: str) -> list[dict]:
        events = [await self.receive()]
        while events[-1]["type"] != kind:
            events.append(await self.receive())
        return events


@pytest.mark.parametrize("recording", RECORDINGS, ids=lambda path: path.stem)
def test_the_gateway_still_does_what_voxt_is_tested_with(
    address: str, recording: Path
) -> None:
    """Voxt's TestRecordedSessions plays the same files to its real client."""

    async def play() -> None:
        call_ids: dict[str, str] = {}
        async with websockets.connect(address) as connection:
            client = Client(connection)
            for line in recording.read_text("utf-8").splitlines():
                message = json.loads(line[2:])
                if line.startswith("> "):
                    if message["type"] == "call_result":
                        message["call_id"] = call_ids[message["call_id"]]
                    await client.send(**message)
                    continue
                event = await client.receive()
                if event["type"] == "call":
                    call_ids[message["call_id"]] = event["call_id"]
                for key in VOLATILE:
                    assert (key in event) == (key in message)
                    event.pop(key, None), message.pop(key, None)
                assert event == message

    assert RECORDINGS
    asyncio.run(play())


async def greet(client: Client) -> None:
    assert (await client.receive())["screen"] == "client"
    await client.send(type="hello", pid=1, screen=True)


async def dictate(client: Client) -> dict:
    """Asks for some typing and returns the call for it."""
    await client.send(type="text", id="r1", text="开始听写，今天天气不错")
    return (await client.until("call"))[-1]


def test_a_client_that_answers_no_calls_is_told_so(address: str) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await client.receive()
            await client.send(type="hello", pid=1)
            await client.send(type="text", id="r1", text="开始听写，今天天气不错")
            events = await client.until("ended")
            assert [event["type"] for event in events] == ["error", "ended"]
            assert events[0]["code"] == "screen"

    asyncio.run(play())


def test_a_client_that_leaves_ends_its_call(address: str) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            left = await dictate(client)
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            await client.send(
                type="call_result", call_id=left["call_id"], output={"result": "done"}
            )
            call = await dictate(client)
            assert call["call_id"] != left["call_id"]
            await client.send(type="stop")
            assert "call" not in [
                event["type"] for event in await client.until("stopped")
            ]

    asyncio.run(play())


def test_only_the_result_of_the_open_call_counts(address: str) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            call = await dictate(client)
            for call_id in ("another", None, ["call-1"]):
                await client.send(
                    type="call_result", call_id=call_id, output={"result": "done"}
                )
            # An output that the gateway cannot read may stand for typed text.
            await client.send(
                type="call_result", call_id=call["call_id"], output="done"
            )
            action = (await client.until("action"))[-1]
            assert action["status"] == "uncertain"

    asyncio.run(play())


def test_the_client_and_not_the_gateway_asks_before_an_action(address: str) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            await client.send(type="text", id="r1", text="开始听写，回车")
            events = await client.until("call")
            assert "confirm_request" not in [event["type"] for event in events]
            assert events[-1]["arguments"] == {"action": "key", "key": "Enter"}
            await client.send(
                type="call_result",
                call_id=events[-1]["call_id"],
                output={"result": "refused", "reason": "declined"},
            )
            events = await client.until("ended")
            assert [event["type"] for event in events] == ["declined", "ended"]

    asyncio.run(play())


@pytest.mark.parametrize("phrase", ["开始听写，", "Start dictation. "])
def test_the_phrase_is_not_typed_while_the_mode_is_on(
    address: str, phrase: str
) -> None:
    async def play() -> None:
        async with websockets.connect(address) as connection:
            client = Client(connection)
            await greet(client)
            for said, typed in (
                (f"{phrase}one", "one"),
                (f"{phrase}two", "two"),
                ("three", "three"),
            ):
                await client.send(type="text", id=typed, text=said)
                call = (await client.until("call"))[-1]
                assert call["arguments"] == {"action": "type", "text": typed}
                await client.send(
                    type="call_result",
                    call_id=call["call_id"],
                    output={"result": "done", "change": "seen"},
                )
                await client.until("ended")

    asyncio.run(play())


def picture(level: int) -> bytes:
    image = io.BytesIO()
    Image.new("L", (64, 40), level).save(image, "JPEG")
    return image.getvalue()


CONTROLS = [
    {"role": "field", "name": "Note", "state": "", "rect": [100, 100, 500, 130]},
    {
        "role": "checkbox",
        "name": "Remember",
        "state": "checked",
        "rect": [100, 150, 120, 170],
    },
    {"role": "button", "name": "Send", "state": "", "rect": [100, 200, 180, 230]},
    # Around Send and larger.
    {"role": "group", "name": "Send later", "state": "", "rect": [90, 190, 600, 300]},
    {"role": "button", "name": "Don't Save", "state": "", "rect": [300, 200, 380, 230]},
    {"role": "button", "name": "Yes", "state": "", "rect": [400, 200, 480, 230]},
]


class Voxt:
    """Answers the calls of a task: a new picture for each look, and results for the clicks in turn."""

    def __init__(self, *results: dict) -> None:
        self.results = list(results)
        self.screen = remote.ClientScreen(self.send)
        self.looks = 0
        self.acts: list[dict] = []

    async def send(self, call: dict) -> None:
        assert call["type"] == "call"
        self.screen.answer(call["call_id"], *self.output(call))

    def output(self, call: dict) -> tuple[dict, str | None]:
        if call["name"] == "act":
            self.acts.append(call["arguments"])
            return self.results.pop(0), None
        self.looks += 1
        output = {
            "view": f"v{self.looks}",
            "window": "w",
            "app": "Mail",
            "title": "Form",
            "size": [1000, 500],
            "image_size": [64, 40],
            "controls": CONTROLS,
            "cut": False,
        }
        image = picture(40 * self.looks % 256)
        return output, base64.b64encode(image).decode()


async def work(
    monkeypatch: pytest.MonkeyPatch,
    voxt: Voxt,
    *replies: str,
    clicks: tuple[int, int] | None = None,
    sender: Callable[[executor.Executor, dict], Awaitable[None]] | None = None,
) -> tuple[executor.Executor, list[dict], list[str]]:
    """Runs a task whose model gives these replies."""
    for module in (executor, browser, checks, tabs):
        monkeypatch.setattr(module, "CLIENT", True)
        monkeypatch.setattr(module, "DESKTOP", True)
        monkeypatch.setattr(module, "MACOS", False)
    for module in (actions, model):
        monkeypatch.setattr(module, "DESKTOP", True)
    monkeypatch.setattr(actions, "CLIENT", True)
    monkeypatch.setattr(browser, "SETTLE_S", 0)
    events: list[dict] = []
    asked: list[str] = []
    waiting = list(replies)

    async def emit(event: dict) -> None:
        events.append(event)

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(json.dumps(json.loads(request.content), ensure_ascii=False))
        delta = {"choices": [{"delta": {"content": waiting.pop(0)}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n"
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as http:
        runner = executor.Executor(
            "http://model/v1", "m", Tabs([voxt.screen]), emit, None, http=http
        )
        runner.click_count = clicks
        if sender is not None:
            voxt.screen.send = functools.partial(sender, runner)
        runner.may_act.set()
        await runner.run("send the form")
    assert not waiting, events
    return runner, events, asked


def test_a_task_looks_and_clicks_through_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt(
        {"result": "done", "change": "seen"}, {"result": "done", "confirmed": True}
    )
    runner, events, asked = asyncio.run(
        work(monkeypatch, voxt, "click #2", "click #3", "done Sent.")
    )
    assert voxt.acts == [
        {"action": "click", "view": "v1", "control": 2, "element": "Remember"},
        {"action": "click", "view": "v2", "control": 3, "element": "Send"},
    ]
    assert "Remember" in asked[0] and "[checked]" in asked[0]
    # The user said yes to Send, so the model is told that it cannot be undone.
    assert "cannot be undone" in asked[2] and "cannot be undone" not in asked[1]
    statuses = [event["status"] for event in events if event["type"] == "action"]
    assert statuses == ["succeeded", "uncertain"]
    # In pixels of the look's picture, which is 64 by 40.
    clicked = [event["px"] for event in events if event["type"] == "action"]
    assert clicked[0] == pytest.approx((7.04, 12.8))
    assert events[-1]["type"] == "done" and events[-1]["answer"] == "Sent."


@contextmanager
def scripted_model(*replies: str) -> Iterator[str]:
    """A model that routes every request to the screen and then gives these replies."""
    waiting = list(replies)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("stream"):
                # The gateway's warm-up also sends a picture.
                asked = "Send the form" in json.dumps(body["messages"])
                text = waiting.pop(0) if asked else "done warm"
                delta = {"choices": [{"delta": {"content": text}}]}
                answer = f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n"
            else:
                call = {"name": "look", "arguments": "{}"}
                calls = [{"id": "1", "type": "function", "function": call}]
                answer = json.dumps({"choices": [{"message": {"tool_calls": calls}}]})
            self.send_response(200)
            self.send_header("Content-Length", str(len(answer.encode())))
            self.end_headers()
            self.wfile.write(answer.encode())

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()


def test_a_real_gateway_works_on_the_clients_screen(tmp_path: Path) -> None:
    async def play(url: str) -> list[dict]:
        async with websockets.connect(url) as connection:
            client = Client(connection)
            await greet(client)
            await client.send(type="text", id="r1", text="Send the form", app="Mail")
            screen = Voxt({"result": "done", "confirmed": True})
            events = []

            async def reply(call_id: str, output: dict, image: str | None) -> None:
                message = {"type": "call_result", "call_id": call_id, "output": output}
                await client.send(**message, **({"image": image} if image else {}))

            while not events or events[-1]["type"] != "ended":
                events.append(await client.receive())
                if events[-1]["type"] == "call":
                    await reply(events[-1]["call_id"], *screen.output(events[-1]))
            return events

    with (
        scripted_model("click #3", "done Sent.") as model,
        running_gateway(tmp_path, model) as url,
    ):
        events = asyncio.run(play(url))
    calls = [
        (event["name"], event["arguments"].get("control"))
        for event in events
        if event["type"] == "call"
    ]
    assert calls == [("look", None), ("act", 3), ("look", None)], events
    assert [event["answer"] for event in events if event["type"] == "done"] == ["Sent."]


@pytest.mark.parametrize(
    "command,control",
    [
        ("click 140 430 Send button", 3),
        ("click 140 430 send", 3),
        # The point is on another control than the one that the model means.
        ("click 140 430 Cancel", None),
        ("click 340 430 Save", None),
        ("click 440 430 No", None),
        ("click 440 430 はい", None),
        ("click 900 900 Send", None),
    ],
)
def test_a_click_by_position_needs_a_listed_control_of_that_name(
    monkeypatch: pytest.MonkeyPatch, command: str, control: int | None
) -> None:
    voxt = Voxt({"result": "done"})
    _, events, asked = asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    assert [act["control"] for act in voxt.acts] == ([control] if control else [])
    assert ("only a control in the Controls list" in asked[1]) == (control is None)


@pytest.mark.parametrize(
    "output,told,status",
    [
        (
            {"result": "failed", "message": "It is disabled."},
            "FAILED: It is dis",
            "failed",
        ),
        (
            {"result": "refused", "message": "Not again."},
            "FAILED: Not again.",
            "failed",
        ),
        ({"result": "unsure"}, "UNSURE:", "uncertain"),
        (
            {"result": "view_changed", "message": "It moved"},
            "It moved. Look at",
            "skipped",
        ),
        ({"result": "refused", "reason": "user_spoke"}, "SKIPPED:", "skipped"),
    ],
)
def test_the_model_looks_again_after_a_click_that_was_not_done(
    monkeypatch: pytest.MonkeyPatch, output: dict, told: str, status: str
) -> None:
    voxt = Voxt(output)
    # The rest of the reply was planned on the first click.
    reply = "click #2\nclick #3"
    _, events, asked = asyncio.run(work(monkeypatch, voxt, reply, "done ok"))
    assert len(voxt.acts) == 1 and voxt.looks == 2
    assert told in asked[1]
    assert status in [event.get("status") for event in events]


def test_counted_clicks_count_although_no_change_was_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt(
        {"result": "done"},
        {"result": "done", "change": "none"},
        {"result": "done", "change": "seen", "checked": "near"},
    )
    replies = ["click #2"] * 3
    _, events, _ = asyncio.run(work(monkeypatch, voxt, *replies, clicks=(3, 1)))
    assert events[-1]["answer"] == "Dispatched 3 clicks."


def test_a_requested_number_of_clicks_is_done_if_the_client_saw_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = [{"result": "done", "change": "seen", "checked": "near"}] * 12
    voxt = StillVoxt(*results, spot=False)
    _, events, _ = asyncio.run(
        work(monkeypatch, voxt, *["click #2"] * 12, clicks=(12, 1))
    )
    assert events[-1]["answer"] == "Dispatched 12 clicks."


class StillVoxt(Voxt):
    """Its screen looks the same in every look, but for a spot of a few pixels in the later ones."""

    def __init__(self, *results: dict, spot: bool) -> None:
        super().__init__(*results)
        self.spot = spot

    def output(self, call: dict) -> tuple[dict, str | None]:
        output, image = super().output(call)
        if image is None:
            return output, None
        still = Image.new("L", (64, 40), 100)
        if self.spot and self.looks > 1:
            still.paste(130, (8, 8, 14, 14))
        encoded = io.BytesIO()
        still.save(encoded, "PNG")
        return output, base64.b64encode(encoded.getvalue()).decode()


@pytest.mark.parametrize("spot,note", [(False, "NO EFFECT:"), (True, "SMALL CHANGE:")])
@pytest.mark.parametrize(
    "change,checked",
    [
        ("seen", "near"),
        ("seen", "control"),
        ("seen", "window"),
        ("none", None),
        (None, None),
    ],
)
def test_the_gateway_judges_the_change_unless_the_client_saw_it_where_it_acted(
    monkeypatch: pytest.MonkeyPatch,
    change: str | None,
    checked: str | None,
    spot: bool,
    note: str,
) -> None:
    result = {"result": "done", "change": change, "checked": checked}
    voxt = StillVoxt(result, spot=spot)
    _, events, asked = asyncio.run(work(monkeypatch, voxt, "click #2", "done ok"))
    judged = checked not in ("near", "control")
    assert (note in asked[1]) == judged
    actions = [event for event in events if event["type"] == "action"]
    codes = {"seen": None, "none": "unchanged", None: "unchecked"}
    assert [event.get("code") for event in actions] == [codes[change]]
    # Voxt's card says "no change seen" for this event.
    told = [event for event in events if event.get("status") == "no_effect"]
    assert len(told) == (judged and not spot)


@pytest.mark.parametrize("checked,clicks", [("window", 3), ("near", 10)])
def test_a_click_that_only_seems_to_work_is_not_repeated_forever(
    monkeypatch: pytest.MonkeyPatch, checked: str, clicks: int
) -> None:
    results = [{"result": "done", "change": "seen", "checked": checked}] * clicks
    voxt = StillVoxt(*results, spot=False)
    _, events, _ = asyncio.run(work(monkeypatch, voxt, *["click #2"] * clicks))
    assert (len(voxt.acts), events[-1]["status"]) == (clicks, "stuck")


def test_an_app_that_was_in_front_already_is_no_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = StillVoxt(*[{"result": "done"}] * 3, spot=False)
    _, events, asked = asyncio.run(work(monkeypatch, voxt, *["open Mail"] * 3))
    assert "NO EFFECT:" in asked[1] and events[-1]["status"] == "stuck"
    assert {e["status"] for e in events if e["type"] == "action"} == {"succeeded"}


@pytest.mark.parametrize("window,left", [("5/7/moved/1", False), ("5/8/at/1", True)])
def test_a_window_that_moved_was_not_left(
    monkeypatch: pytest.MonkeyPatch, window: str, left: bool
) -> None:
    for module in (executor, model):
        monkeypatch.setattr(module, "NOTES", True)

    class MovingVoxt(Voxt):
        def output(self, call: dict) -> tuple[dict, str | None]:
            output, image = super().output(call)
            if image is not None:
                output["window"] = "5/7/at/1" if self.looks == 1 else window
            return output, image

    voxt = MovingVoxt({"result": "done", "change": "seen"})
    _, _, asked = asyncio.run(work(monkeypatch, voxt, "click #2", "done ok"))
    assert ("NOT NOTED" in asked[1]) == left


def test_a_change_that_the_client_saw_is_not_about_a_later_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = StillVoxt({"result": "done", "change": "seen"}, spot=False)
    replies = ["click #2", "wait", "done ok"]
    _, _, asked = asyncio.run(work(monkeypatch, voxt, *replies))
    assert "NOTHING HAPPENED" not in asked[1] and "NOTHING HAPPENED" in asked[2]


@pytest.mark.parametrize("reason", ["declined", "stopped", "user_input"])
def test_the_users_refusal_ends_the_task(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    voxt = Voxt({"result": "refused", "reason": reason})
    _, events, _ = asyncio.run(work(monkeypatch, voxt, "click #3"))
    ends = [event["type"] for event in events if event["type"] in ("declined", "done")]
    assert ends == (["declined"] if reason == "declined" else [])


@pytest.mark.parametrize("reason", [None, "user_spoke"])
def test_a_screen_that_keeps_changing_ends_the_task_but_words_do_not(
    monkeypatch: pytest.MonkeyPatch, reason: str | None
) -> None:
    result = {"result": "refused" if reason else "view_changed", "reason": reason}
    result["message"] = "Covered."
    voxt = Voxt(*[result] * 3)
    run = work(monkeypatch, voxt, *["click #3"] * 3, *(["done ok"] if reason else []))
    if reason:
        assert asyncio.run(run)[1][-1]["answer"] == "ok"
    else:
        with pytest.raises(PlaywrightError, match="click Send was not done: Covered."):
            asyncio.run(run)


def test_a_reply_that_got_something_done_is_no_sign_of_a_changing_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt(*[{"result": "done"}, {"result": "view_changed"}] * 4)
    replies = ["click #2\nclick #3"] * 4
    _, events, _ = asyncio.run(work(monkeypatch, voxt, *replies, "done ok"))
    assert len(voxt.acts) == 8 and events[-1]["answer"] == "ok"


def test_the_model_is_told_the_window_of_the_look(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt()
    voxt.screen.app = "Notes"
    _, _, asked = asyncio.run(work(monkeypatch, voxt, "done ok"))
    assert "Active window: Mail - Form" in asked[0]
    # The router still gets the app where the user spoke.
    assert asyncio.run(voxt.screen.title()) == "Notes"


def test_no_look_while_the_user_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Voxt's own window may be in front then, and a look at it fails."""
    voxt = Voxt({"result": "refused", "reason": "user_spoke"})
    looks: list[bool] = []

    async def writing(runner: executor.Executor, call: dict) -> None:
        looks.append(runner.may_act.is_set())
        if call["name"] == "act" or len(looks) == 3:
            runner.may_act.clear()
            asyncio.get_running_loop().call_later(0.05, runner.may_act.set)
        if len(looks) == 3:
            output = {"error": "Voxt itself is in front."}
            voxt.screen.answer(call["call_id"], output)
        else:
            await voxt.send(call)

    _, events, _ = asyncio.run(
        work(monkeypatch, voxt, "click #3", "done ok", sender=writing)
    )
    assert looks == [True] * 4 and events[-1]["answer"] == "ok"


@pytest.mark.parametrize("stop", [False, True])
def test_no_click_goes_out_while_the_user_speaks_or_after_a_stop(
    monkeypatch: pytest.MonkeyPatch, stop: bool
) -> None:
    voxt = Voxt({"result": "done"})
    allowed: list[bool] = []

    async def speaking(runner: executor.Executor, call: dict) -> None:
        allowed.append(runner.may_act.is_set())
        await voxt.send(call)
        if voxt.looks == 1 and not voxt.acts:
            runner.may_act.clear()
            if stop:
                runner.stopped.set()
            asyncio.get_running_loop().call_later(0.05, runner.may_act.set)

    replies = ["click #3"] if stop else ["click #3", "done ok"]
    asyncio.run(work(monkeypatch, voxt, *replies, sender=speaking))
    assert all(allowed) and len(voxt.acts) == (0 if stop else 1)


def test_a_stop_during_the_wait_for_a_look_ends_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt({"result": "refused", "reason": "user_spoke"})

    async def writing(runner: executor.Executor, call: dict) -> None:
        await voxt.send(call)
        if call["name"] == "act":
            runner.may_act.clear()
            runner.stopped.set()
            asyncio.get_running_loop().call_later(0.05, runner.may_act.set)

    asyncio.run(work(monkeypatch, voxt, "click #3", sender=writing))
    assert voxt.looks == 1


@pytest.mark.parametrize("reason", ["stopped", "user_input"])
def test_a_look_that_the_user_ended_is_no_error(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    voxt = Voxt()

    async def ended(runner: executor.Executor, call: dict) -> None:
        output = {"error": "The task was stopped.", "reason": reason}
        voxt.screen.answer(call["call_id"], output)

    _, events, _ = asyncio.run(work(monkeypatch, voxt, sender=ended))
    assert not [event for event in events if event["type"] in ("done", "error")]


def test_the_model_is_offered_only_what_the_client_can_do() -> None:
    """The prompt is made on import, so in another process."""
    code = (
        "from gateway import config;"
        "config.settings = config.from_command_line(['--client-screen']);"
        "from gateway.executor.prompts import SYSTEM_PROMPT; print(SYSTEM_PROMPT)"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=FOLDER, capture_output=True, check=True
    )
    commands = {line.split(" ")[0] for line in run.stdout.decode().splitlines()}
    offered = {"open", "click", "type", "type_json", "enter", "key", "wait", "done"}
    assert offered <= commands and not {"double", "drag", "scroll"} & commands
    assert b"write hold KEY MS" in run.stdout
    refused = run.stdout.split(b"You cannot ")[-1]
    assert refused.startswith(b"double-click, right-click, drag, scroll or click with")
    # Without the rule, Return in a chat box sends unasked: nothing on the screen says that it does.
    assert b"then ask enter, where enter sends a message" in run.stdout
    assert b"\nask click #N " in run.stdout and b"click X Y" not in run.stdout


@pytest.mark.parametrize(
    "output,image,error",
    [
        ({"error": "Voxt has no Accessibility permission."}, None, "no Accessibility"),
        ({"view": "v1"}, "", "cannot be read"),
        ({}, None, "cannot be read"),
    ],
)
def test_a_look_that_failed_says_why(
    output: dict, image: str | None, error: str
) -> None:
    with pytest.raises(PlaywrightError, match=error):
        remote.read_look(output, image)


def test_a_client_that_does_not_show_its_screen_is_given_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def silent(call: dict) -> None:
        pass

    monkeypatch.setattr(remote, "LOOK_TIMEOUT_S", 0.01)
    with pytest.raises(PlaywrightError, match="in time"):
        asyncio.run(remote.ClientScreen(silent).look())


def test_the_router_is_told_of_a_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also on a computer that is not a Mac, and although the gateway itself touches none."""
    monkeypatch.setattr(router, "CLIENT", True)
    monkeypatch.setattr(router, "DESKTOP", True)
    monkeypatch.setattr(router, "MACOS", False)
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.content.decode())
        call = {"function": {"name": "look", "arguments": "{}"}}
        message = {"tool_calls": [{"id": "1", "type": "function", **call}]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as http:
            await router.route_request(
                http, "http://model/v1", "m", "find the mail", [], "", ""
            )

    asyncio.run(run())
    assert "Command+s" in asked[0] and "controls a Mac" in asked[0]
    assert "Windows" not in asked[0] and "Alt+F4" not in asked[0]
