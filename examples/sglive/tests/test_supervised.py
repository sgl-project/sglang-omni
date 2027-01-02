"""The gateway as a child of another program: --supervised and --permissions."""

from __future__ import annotations

import http.client
import http.server
import json
import os
import runpy
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest
from gateway import config
from gateway.executor.requests import (
    LINE_MAX_TOKENS,
    REASONING_TOKENS,
    line_body,
    with_call_id,
    with_reasoning,
)
from websockets.exceptions import InvalidStatus
from websockets.sync.client import ClientConnection, connect

ROOT = Path(__file__).parents[1]
LOCAL_URL = "http://localhost/v1"
KEY = "sk-test-key-of-the-user"
TOKEN = "test-token-0123456789-0123456789"
COMMAND = [sys.executable, "-m", "gateway", "--supervised", "--client-screen"]
# The real start, with a task of its own that the client's words begin. The real hold and drag of the Mac run with a post that only writes down which events it got.
HOLDING = """
import asyncio, pathlib, sys, time
from gateway import config, supervised
config.settings = config.from_command_line(["--supervised", "--client-screen"])
from gateway.session.gateway import Gateway
log, held = pathlib.Path(sys.argv[1]), sys.argv[2]

def write(event):
    with log.open("a") as file:
        file.write(f"{event} ")

if held in ("key", "button"):
    import Quartz as Q
    from gateway.desktop import macos_input
    macos_input.post = lambda event: write(Q.CGEventGetType(event))

async def nothing():
    pass

async def work():
    if held == "key":
        await macos_input.hold("w+a", 60000, lambda: None)
    elif held == "button":
        await macos_input.drag(1, 1, 9, 9, nothing, step_count=100000)
    write("down")
    try:
        if held == "stuck":
            time.sleep(60)
        await asyncio.Event().wait()
    finally:
        await asyncio.sleep(0.3)
        print("letting go", file=sys.stderr, flush=True)
        write("up")

def start_text(self, *arguments):
    self.task = asyncio.create_task(work())

Gateway.start_text = start_text
supervised.EXIT_LIMIT_S = 1 if held == "stuck" else 10
sys.exit(supervised.run())
"""
ON_A_MAC = pytest.mark.skipif(sys.platform != "darwin", reason="macOS input")
NOT_ON_WINDOWS = pytest.mark.skipif(
    sys.platform == "win32", reason="needs ps or SIGTERM"
)


@pytest.fixture
def launch() -> Iterator[Callable[[list[str]], tuple[subprocess.Popen[bytes], int]]]:
    processes = []

    def ready(
        command: list[str], **start_line: object
    ) -> tuple[subprocess.Popen[bytes], int]:
        pipe = subprocess.PIPE
        process = subprocess.Popen(
            command, cwd=ROOT, stdin=pipe, stdout=pipe, stderr=pipe, bufsize=0
        )
        processes.append(process)
        line = {"token": TOKEN, "key": KEY, **start_line}
        process.stdin.write(json.dumps(line).encode() + b"\n")
        event = json.loads(process.stdout.readline())
        assert event == {"event": "ready", "port": event["port"]}
        return process, event["port"]

    yield ready
    for process in processes:
        process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()


def client(port: int, token: str = TOKEN) -> ClientConnection:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return connect(f"ws://127.0.0.1:{port}/ws", additional_headers=headers, proxy=None)


@pytest.fixture
def model_server() -> Iterator[http.server.ThreadingHTTPServer]:
    """Refuses every request, with the key in the reply as some services do."""

    class Refusal(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.server.seen.append(self.headers["Authorization"])
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.server.bodies.append(json.loads(body))
            self.send_response(401)
            self.end_headers()
            self.wfile.write(self.headers["Authorization"].encode())

        def do_GET(self) -> None:
            self.send_response(404)
            self.end_headers()

        def log_message(self, *arguments: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refusal)
    server.seen, server.bodies = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_only_the_token_opens_the_gateway(launch) -> None:
    _, port = launch(COMMAND)
    for token in ("", "wrong", TOKEN[:-1], f"{TOKEN}x"):
        with pytest.raises(InvalidStatus) as refused:
            client(port, token)
        assert refused.value.response.status_code == 403
    for path in ("/", "/metrics", "/docs", "/openapi.json"):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        connection.request("GET", path, headers={"Authorization": f"Bearer {TOKEN}"})
        assert connection.getresponse().status == 404
        connection.close()
    with client(port) as socket:
        assert json.loads(socket.recv()) == {"type": "ready", "screen": "client"}


@NOT_ON_WINDOWS
def test_the_key_reaches_the_model_and_nothing_else(launch, model_server) -> None:
    address = f"http://127.0.0.1:{model_server.server_port}/v1"
    shape = {
        "max_tokens_field": "max_completion_tokens",
        "extra_body": {"thinking": {"type": "disabled"}, "temperature": None},
    }
    process, port = launch([*COMMAND, "--executor-base-url", address], request=shape)
    shown = subprocess.run(
        ["ps", "-ww", "-o", "command=", "-p", str(process.pid)], capture_output=True
    ).stdout.decode()
    assert "--supervised" in shown
    with client(port) as socket:
        socket.send(json.dumps({"type": "hello", "screen": True}))
        socket.send(json.dumps({"type": "text", "text": "open the settings"}))
        while json.loads(message := socket.recv(timeout=30))["type"] != "error":
            shown += message
        shown += message
    process.stdin.close()
    shown += process.stdout.read().decode() + process.stderr.read().decode()
    assert process.wait(10) == 0
    assert set(model_server.seen) == {f"Bearer {KEY}"}
    # Every request has the shape, also those of the start.
    for body in model_server.bodies:
        assert body["thinking"] == {"type": "disabled"}
        assert body["max_completion_tokens"] > 0
        assert not body.keys() & {
            "max_tokens",
            "temperature",
            "priority",
            "chat_template_kwargs",
        }
    assert KEY not in shown and TOKEN not in shown


def begin_task(socket: ClientConnection, log: Path, pressed: str) -> None:
    socket.send(json.dumps({"type": "text", "text": "hold it"}))
    deadline = time.monotonic() + 10
    while not log.exists() or not log.read_text().startswith(pressed):
        assert time.monotonic() < deadline
        time.sleep(0.02)


# In the log: 10 and 11 are a key down and up, 1 and 2 the mouse button down and up, 5 and 6 a move and a drag.
@pytest.mark.parametrize(
    "is_terminated", [False, pytest.param(True, marks=NOT_ON_WINDOWS)]
)
@pytest.mark.parametrize(
    ("held", "pressed", "released"),
    [
        ("", "down ", "down up "),
        pytest.param("key", "10 10 ", "10 10 11 11 ", marks=ON_A_MAC),
        pytest.param("button", "5 1 6 ", "6 2 ", marks=ON_A_MAC),
    ],
)
def test_the_end_lets_go_of_what_a_task_holds(
    launch, tmp_path: Path, held: str, pressed: str, released: str, is_terminated: bool
) -> None:
    log = tmp_path / "posted"
    process, port = launch([sys.executable, "-c", HOLDING, str(log), held])
    with client(port) as socket:
        begin_task(socket, log, pressed)
        if is_terminated:
            process.terminate()
        else:
            # The supervisor crashed: nobody reads the output any more.
            process.stdout.close()
            process.stderr.close()
            process.stdin.close()
        assert process.wait(9) == (-signal.SIGTERM if is_terminated else 0)
    assert log.read_text().endswith(released)


def test_the_end_of_input_ends_a_stuck_gateway(launch, tmp_path: Path) -> None:
    log = tmp_path / "posted"
    process, port = launch([sys.executable, "-c", HOLDING, str(log), "stuck"])
    with client(port) as socket:
        begin_task(socket, log, "down ")
        process.stdin.close()
        assert process.wait(9) == 4


@pytest.mark.parametrize("line", [b'{"mic": tr', b'{"mic": true}\n', b"unknown\n"])
def test_an_ignored_line_of_a_crashed_supervisor_does_not_keep_the_gateway(
    launch, line: bytes
) -> None:
    """The message about the line failed, and the gateway ran on with an open microphone."""
    process, _ = launch(COMMAND)
    process.stdout.close()
    process.stderr.close()
    process.stdin.write(line)
    process.stdin.close()
    assert process.wait(9) == 0


@pytest.mark.parametrize(
    "line",
    [
        "",
        KEY,
        json.dumps({"key": KEY}),
        json.dumps({"key": KEY, "token": "short"}),
        json.dumps({"key": f"{KEY}\n", "token": TOKEN}),
        json.dumps({"key": f"{KEY}é", "token": TOKEN}),
        json.dumps({KEY: "", "token": TOKEN}),
        json.dumps({"key": KEY, "token": TOKEN, "request": {"extra_body": [KEY]}}),
    ],
)
def test_a_bad_line_ends_the_start_without_showing_it(line: str) -> None:
    done = subprocess.run(COMMAND, cwd=ROOT, input=line.encode(), capture_output=True)
    assert (done.returncode, done.stdout) == (2, b"")
    assert b"bad line on standard input" in done.stderr
    assert KEY.encode() not in done.stderr and TOKEN.encode() not in done.stderr


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ([], "requires --desktop or --client-screen"),
        (["--client-screen", "--port", "8900"], "chooses the address"),
        (["--client-screen", "--host", "0.0.0.0"], "chooses the address"),
        (["--desktop", "--native-client", "--port", "8900"], "chooses the address"),
        (
            ["--desktop", "--native-client"],
            None if sys.platform == "darwin" else "--native-client requires macOS",
        ),
        (["--desktop", "--no-status-bar"], None),
    ],
)
def test_supervised_refuses_what_it_cannot_keep_safe(
    capsys: pytest.CaptureFixture[str], arguments: list[str], reason: str | None
) -> None:
    if reason is None:
        assert config.from_command_line(["--supervised", *arguments]).supervised
    else:
        with pytest.raises(SystemExit):
            config.from_command_line(["--supervised", *arguments])
        assert reason in capsys.readouterr().err


def test_a_failed_start_says_why_and_is_not_ready() -> None:
    program = """
import sys
from gateway import config, supervised
config.settings = config.from_command_line(["--supervised", "--client-screen"])
from gateway import server

def refuse(broadcast):
    raise RuntimeError("Screen Recording is not allowed")

server.ClientScreen = refuse
sys.exit(supervised.run())
"""
    with subprocess.Popen(
        [sys.executable, "-c", program],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    ) as process:
        process.stdin.write(json.dumps({"token": TOKEN, "key": KEY}).encode() + b"\n")
        # Standard input stays open, as Voxt keeps it.
        assert process.wait(30) == 3
        assert process.stdout.read() == b""
        errors = process.stderr.read().decode()
    assert "Screen Recording is not allowed" in errors
    assert "AttributeError" not in errors
    assert KEY not in errors and TOKEN not in errors


def test_the_libraries_load_before_the_start_line() -> None:
    """Voxt keeps a process waiting for that line, so that the bar opens at once."""
    script = "import sys; from gateway import supervised; print(*sys.modules)"
    loaded = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    libraries = {"anthropic", "playwright.async_api"}
    if sys.platform == "darwin":
        libraries |= {"ApplicationServices", "ScreenCaptureKit"}
    assert libraries <= set(loaded)


def test_permissions_only_reads_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The stand-ins have only the three calls that open no dialog, so any other one fails."""
    accessibility, quartz = ModuleType("ApplicationServices"), ModuleType("Quartz")
    accessibility.AXIsProcessTrusted = lambda: 1
    quartz.CGPreflightScreenCaptureAccess = lambda: False
    quartz.CGPreflightListenEventAccess = lambda: True
    monkeypatch.setitem(sys.modules, "ApplicationServices", accessibility)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.delitem(sys.modules, "gateway.desktop.permissions", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "argv", ["gateway", "--permissions"])
    monkeypatch.setattr(config, "settings", config.settings)
    monkeypatch.delitem(sys.modules, "gateway.__main__", raising=False)
    runpy.run_module("gateway", run_name="__main__")
    monkeypatch.delitem(sys.modules, "gateway.desktop.permissions")
    assert json.loads(capsys.readouterr().out) == {
        "accessibility": True,
        "screen_recording": False,
        "input_monitoring": True,
    }


@pytest.mark.parametrize("reasoning", [None, "low"])
def test_a_request_shape_replaces_the_sglang_fields(
    monkeypatch: pytest.MonkeyPatch, reasoning: str | None
) -> None:
    def request() -> dict:
        return with_reasoning(line_body("m", "image", "text"), reasoning, LOCAL_URL)

    plain = request()
    assert ("chat_template_kwargs" in plain) == (reasoning is None)
    assert plain["stream_options"]["continuous_usage_stats"]
    own = "http://127.0.0.1:30000/v1"
    assert with_call_id(plain, "call", own)["rid"] == "call"
    # A custom service of Voxt has no shape and can be a hosted API, which rejects the field.
    assert with_call_id(plain, "call", "https://api.example.com/v1") == plain
    shape = config.RequestShape(
        max_tokens_field="max_completion_tokens",
        extra_body={"stream_options": {"extra": 1}, "temperature": None, "top_p": 0.5},
    )
    monkeypatch.setattr(config, "request_shape", shape)
    expected = {
        name: value
        for name, value in plain.items()
        if name not in ("max_tokens", "temperature", "chat_template_kwargs")
    }
    assert request() == {
        **expected,
        "max_completion_tokens": plain["max_tokens"],
        "stream_options": {"include_usage": True, "extra": 1},
        "top_p": 0.5,
    }
    assert "rid" not in with_call_id(request(), "call", own)


def test_a_public_sglang_server_can_still_turn_thinking_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    monkeypatch.setattr(config, "request_shape", config.RequestShape(extra_body=extra))
    body = with_reasoning(
        line_body("m", "image", "text"), None, "https://api.example.org/v1"
    )
    assert body["chat_template_kwargs"] == extra["chat_template_kwargs"]
    assert body["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("is_known_to_voxt", [False, True])
@pytest.mark.parametrize(
    ("model", "temperature"),
    [
        ("kimi-k3", None),
        ("kimi-k3.1-pro", None),
        ("moonshotai/Kimi-K3", None),
        ("kimi-k2.7-code", None),
        ("kimi-k2.6", None),
        ("kimi-k2.5", None),
        ("kimi-k2", 0),
        ("Qwen/Qwen3.8-27B", 0),
    ],
)
def test_kimi_k3_gets_no_temperature(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    temperature: int | None,
    is_known_to_voxt: bool,
) -> None:
    """Moonshot answers with an error to any temperature but 1 for Kimi K3."""
    shape = config.RequestShape() if is_known_to_voxt else None
    monkeypatch.setattr(config, "request_shape", shape)
    body = with_reasoning(line_body(model, "image", "text"), "low", LOCAL_URL)
    assert body.get("temperature") == temperature


@pytest.mark.parametrize("temperature", [None, 1])
def test_a_request_shape_keeps_its_token_field_for_openai_models(
    monkeypatch: pytest.MonkeyPatch, temperature: int | None
) -> None:
    """GPT-6 answers 400 to the gateway's own temperature, but the user can set one in Voxt."""
    extra_body = {} if temperature is None else {"temperature": temperature}
    shape = config.RequestShape(max_tokens_field="max_tokens", extra_body=extra_body)
    monkeypatch.setattr(config, "request_shape", shape)
    body = with_reasoning(line_body("openai/gpt-6", "image", "text"), None, LOCAL_URL)
    assert body.get("temperature") == temperature
    assert body["max_tokens"] == LINE_MAX_TOKENS
    assert "max_completion_tokens" not in body


@pytest.mark.parametrize(
    ("model", "reasoning", "thinking", "effort", "sent"),
    [
        ("kimi-k3", None, "disabled", "low", None),
        ("moonshotai/Kimi-K3.1-Pro", "high", "disabled", "high", None),
        ("kimi-k3", None, "enabled", None, "enabled"),
        ("kimi-k2.7-code", None, "disabled", "low", None),
        ("kimi-k2.6", None, "disabled", None, "disabled"),
    ],
)
def test_kimi_k3_thinks_at_low_effort_where_voxt_turns_thinking_off(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    reasoning: str | None,
    thinking: str,
    effort: str | None,
    sent: str | None,
) -> None:
    """Voxt sends the same switch for all of Moonshot's models, and the older ones follow it."""
    shape = config.RequestShape(extra_body={"thinking": {"type": thinking}})
    monkeypatch.setattr(config, "request_shape", shape)
    for _ in range(2):
        body = with_reasoning(line_body(model, "image", "text"), reasoning, LOCAL_URL)
        assert body.get("reasoning_effort") == effort
        assert body.get("thinking") == ({"type": sent} if sent else None)
        thinks = model != "kimi-k2.6"
        assert body["max_tokens"] == LINE_MAX_TOKENS + thinks * REASONING_TOKENS


def test_an_effort_set_in_voxt_wins_for_kimi_k3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extra_body = {"thinking": {"type": "disabled"}, "reasoning_effort": "max"}
    shape = config.RequestShape(extra_body=extra_body)
    monkeypatch.setattr(config, "request_shape", shape)
    body = with_reasoning(line_body("kimi-k3", "image", "text"), None, LOCAL_URL)
    assert body["reasoning_effort"] == "max"


def test_kimi_k3_keeps_its_own_effort_when_nothing_is_set() -> None:
    """At low effort it finished a third sooner, but fewer tasks succeeded."""
    body = with_reasoning(line_body("kimi-k3", "image", "text"), None, LOCAL_URL)
    assert "reasoning_effort" not in body


def test_start_line_accepts_optional_decision_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gateway.executor.requests import executor_headers
    from gateway.supervised import StartLine, set_credentials

    old = StartLine.model_validate({"token": TOKEN, "key": KEY})
    assert old.decision_key == "" and old.decision_request is None
    start = StartLine.model_validate(
        {
            "token": TOKEN,
            "key": KEY,
            "decision_key": "sk-decision",
            "decision_request": {
                "max_tokens_field": "max_completion_tokens",
                "extra_body": {"top_p": 0.5},
            },
        }
    )
    monkeypatch.setattr(
        os, "environ", {"EXECUTOR_API_KEY": "previous", "DECISION_API_KEY": "previous"}
    )
    set_credentials(start.key, start.decision_key)
    assert executor_headers("DECISION_API_KEY") == {
        "Authorization": "Bearer sk-decision"
    }
    assert start.decision_request == config.RequestShape(
        max_tokens_field="max_completion_tokens", extra_body={"top_p": 0.5}
    )
