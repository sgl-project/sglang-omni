"""SGLive's own bar and microphone in a supervised gateway, with the stand-ins of native_stand_ins.py."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from gateway import child_process, native_client
from gateway.session.bar_control import STARTED_S
from gateway.session.failures import LOG_PREFIX

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS")
ROOT = Path(__file__).parents[1]
KEY = "sk-test-key-of-the-user"
TOKEN = "test-token-0123456789-0123456789"
SECRET = "secret-of-the-address"
KEY_UP = "11"


def bar_errors(gateway: Gateway) -> list[str]:
    events = [json.loads(line) for line in gateway.read("bar.events").splitlines()]
    return [event["message"] for event in events if event["type"] == "error"]


def wait_for(condition: Callable[[], object], seconds: float = 20) -> object:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if result := condition():
            return result
        time.sleep(0.02)
    pytest.fail("waited too long")


def is_running(process_id: str) -> bool:
    try:
        os.kill(int(process_id), 0)
    except ProcessLookupError:
        return False
    return True


class Gateway:
    def __init__(
        self, folder: Path, address: str, modes: str, session_logs: Path
    ) -> None:
        self.folder = folder
        for name in ("bar.pipe", "keys.pipe"):
            os.mkfifo(folder / name)
        microphone = folder / "microphone"
        stand_ins = ROOT / "tests" / "native_stand_ins.py"
        microphone.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{stand_ins}" --microphone "$@"\n'
        )
        microphone.chmod(0o755)
        self.errors = (folder / "errors").open("w")
        self.process = subprocess.Popen(
            [
                sys.executable,
                str(stand_ins),
                "--supervised",
                "--desktop",
                "--native-client",
                "--executor-base-url",
                f"{address}/v1",
                "--session-log-dir",
                str(session_logs),
            ],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            bufsize=0,
            env={
                **os.environ,
                "PYTHONPATH": str(ROOT),
                "STAND_INS": str(folder),
                "STAND_IN_MODES": modes,
                "ANTHROPIC_API_KEY": "sk-of-the-environment",
                # The stand-in Mac has no screen to prefill from.
                "LISTEN_PREFILL": "0",
            },
        )
        self.events: list[dict[str, object]] = []
        threading.Thread(target=self.read_events, daemon=True).start()
        self.send(token=TOKEN, key=KEY, asr_base_url=f"{address}/{SECRET}/v1")

    def read_events(self) -> None:
        for line in self.process.stdout:
            self.events.append(json.loads(line))

    def send(self, **line: object) -> None:
        self.process.stdin.write(json.dumps(line).encode() + b"\n")

    def tell(self, pipe: str, line: str) -> None:
        with (self.folder / pipe).open("w") as file:
            file.write(f"{line}\n")

    def press(self, command: str) -> None:
        self.tell("bar.pipe", json.dumps({"type": "bar_command", "command": command}))

    def read(self, name: str) -> str:
        path = self.folder / name
        return path.read_text() if path.exists() else ""

    def mics(self) -> list[bool]:
        return [event["active"] for event in self.events if event["event"] == "mic"]

    def begin(self) -> None:
        wait_for(lambda: self.events)
        assert self.events[0]["event"] == "ready"

    def hold_a_key(self) -> None:
        self.tell("bar.pipe", '{"type": "bar_text", "text": "go left"}')
        wait_for(lambda: "10" in self.read("events").split())

    def children_are_gone(self) -> bool:
        return not any(
            is_running(process_id)
            for name in ("bar.pid", "microphone.pid")
            for process_id in self.read(name).split()
        )

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        for process_id in (self.read("bar.pid") + self.read("microphone.pid")).split():
            if is_running(process_id):
                os.kill(int(process_id), signal.SIGKILL)
        self.process.stdin.close()
        self.errors.close()


@pytest.fixture
def recognizer() -> Iterator[http.server.ThreadingHTTPServer]:
    """The transcription address; every other one refuses."""

    class Reply(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            is_request = self.path == "/v1/chat/completions"
            if is_request:
                self.server.requests.append(body.decode())
            is_speech = self.path == f"/{SECRET}/v1/audio/transcriptions"
            # The warm-up sends silence.
            if is_speech and b"\x00\x40" * 64 in body:
                self.server.heard.append(len(body))
                self.server.may_reply.wait(20)
            # A router that names no action leaves the request to the executor.
            choice = {"message": {"content": ""}, "finish_reason": "stop"}
            if (
                is_request
                and self.server.caption_reply
                and any(
                    t["function"]["name"] == "voxt_captions"
                    for t in json.loads(body).get("tools", [])
                )
            ):
                call = {
                    "function": {
                        "name": "voxt_captions",
                        "arguments": {"operation": self.server.caption_reply},
                    }
                }
                choice = {
                    "message": {"tool_calls": [call]},
                    "finish_reason": "tool_calls",
                }
            text = json.dumps(
                {"text": self.server.transcript, "choices": [choice]}
            ).encode()
            self.send_response(self.server.status if is_speech or is_request else 401)
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)

        def do_GET(self) -> None:
            self.send_error(404)

        def log_message(self, *arguments: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Reply)
    server.heard, server.requests = [], []
    server.caption_reply = None
    server.transcript = "hello"
    server.status, server.may_reply = 200, threading.Event()
    server.may_reply.set()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.may_reply.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def launch(tmp_path: Path, recognizer) -> Iterator[Callable[..., Gateway]]:
    gateways = []

    def start(modes: str = "") -> Gateway:
        address = f"http://127.0.0.1:{recognizer.server_port}"
        folder = tmp_path / str(len(gateways))
        folder.mkdir()
        gateways.append(Gateway(folder, address, modes, tmp_path / "session-logs"))
        return gateways[-1]

    yield start
    for gateway in gateways:
        gateway.close()


def test_ready_waits_for_a_bar_that_answers(launch) -> None:
    gateway = launch("bar-is-mute")
    wait_for(lambda: "pointer_lock" in gateway.read("bar.events"))
    time.sleep(1)
    assert gateway.events == []
    # The bar has not been shown either.
    assert '"connected": true' not in gateway.read("bar.events")
    gateway.tell("bar.pipe", '{"type": "bar_ack", "id": 1}')
    for number in range(2, 20):
        if gateway.events:
            break
        gateway.tell("bar.pipe", json.dumps({"type": "bar_ack", "id": number}))
        time.sleep(0.3)
    gateway.begin()
    wait_for(lambda: '"native_controls": true' in gateway.read("bar.events"))


def test_the_bar_says_that_sglive_has_started(launch) -> None:
    """Chenyang chose this. test_approved_start.py locks the words."""
    gateway = launch()
    gateway.begin()
    wait_for(lambda: '"native_controls": true' in gateway.read("bar.events"))

    def started() -> list[bool]:
        events = [json.loads(line) for line in gateway.read("bar.events").splitlines()]
        return [event["shown"] for event in events if event["type"] == "started"]

    # Not before the supervisor says so: it knows whether the microphone is still to open.
    time.sleep(0.5)
    assert started() == []
    gateway.send(started=True)
    wait_for(lambda: started() == [True], 1)
    wait_for(lambda: started() == [True, False], STARTED_S + 2)


def test_the_microphone_follows_the_supervisor_and_the_bar(launch) -> None:
    gateway = launch()
    gateway.begin()
    time.sleep(0.5)
    assert gateway.read("microphone.pid") == "", "the microphone opened by itself"
    gateway.send(mic=True)
    # It comes while the microphone still opens, and counts all the same.
    gateway.send(mic=False)
    wait_for(lambda: gateway.mics() == [True, False])
    gateway.press("toggle_mic")
    wait_for(lambda: gateway.mics() == [True, False, True])
    gateway.send(mic=True)
    wait_for(lambda: gateway.mics() == [True, False, True, True])
    gateway.process.stdin.write(b'{"mic": "sk-secret"}\nnot JSON\n{"mic": 1}\n')
    gateway.send(stop=False)
    gateway.process.stdin.write(b"x" * 70000 + b'{"mic": false}\n')
    gateway.send(mic=False, hold=True)
    wait_for(lambda: gateway.read("errors").count("ignored a line") == 6)
    assert "sk-secret" not in gateway.read("errors")
    assert gateway.mics() == [True, False, True, True]
    assert {event["event"] for event in gateway.events} == {"ready", "mic"}
    errors = gateway.read("errors")
    for line in ("Voxt turns it on", "the bar turns it on", "it is on"):
        assert f"SGLive microphone: {line}\n" in errors


def test_the_microphone_is_raw_while_another_recording_uses_it(launch) -> None:
    """Its echo cancellation made the recording of a meeting 35 dB quieter."""
    gateway = launch()
    gateway.begin()
    gateway.send(raw_mic=True)
    # The user also opens it on the bar, which the supervisor does not see.
    gateway.press("toggle_mic")
    wait_for(lambda: gateway.mics() == [True])
    gateway.send(raw_mic=False)
    gateway.send(mic=False)
    gateway.send(mic=True)
    wait_for(lambda: gateway.read("microphone.raw").split() == ["True", "False"])


def test_typing_in_the_bar_is_reported(launch) -> None:
    """Voxt has shortcuts of one letter, which must not take what is typed here."""
    gateway = launch()
    gateway.begin()
    # Every way out of the field: Esc, a sent command, and an answer to a question.
    for ending in (
        {"type": "bar_command", "command": "cancel_compose"},
        {"type": "bar_text", "text": "go left"},
        {"type": "question_response", "id": 1, "text": "yes"},
    ):
        del gateway.events[1:]
        gateway.press("compose")
        wait_for(lambda: gateway.events[1:] == [{"event": "typing", "active": True}])
        gateway.tell("bar.pipe", json.dumps(ending))
        wait_for(lambda: len(gateway.events) == 3)
        assert gateway.events[2] == {"event": "typing", "active": False}


def test_a_microphone_that_does_not_open_is_reported(launch) -> None:
    """The supervisor went on believing that it was on, so the user's next press asked for off and did nothing."""
    gateway = launch("microphone-fails")
    gateway.begin()
    for count in (1, 2):
        gateway.send(mic=True)
        wait_for(lambda: gateway.mics() == [False] * count)


def test_the_children_and_the_output_get_no_secret(launch, recognizer) -> None:
    recognizer.status = 500
    gateway = launch()
    gateway.begin()
    (gateway.folder / "speaking").touch()
    gateway.send(mic=True)
    wait_for(gateway.mics)
    time.sleep(0.5)
    (gateway.folder / "speaking").unlink()
    wait_for(lambda: '"type": "error"' in gateway.read("bar.events"))
    assert bar_errors(gateway) == ["语音识别失败，请到 Voxt 的“AI 与语音”检查。"]
    assert "Speech recognition answered HTTP 500" in gateway.read("errors")
    for name in ("bar", "microphone"):
        environment = json.loads(gateway.read(f"{name}.environment"))
        assert "PATH" in environment
        assert not any(variable.endswith("_API_KEY") for variable in environment)
    seen = "".join(
        gateway.read(name)
        for name in (
            "bar.environment",
            "microphone.environment",
            "bar.events",
            "errors",
        )
    ) + json.dumps(gateway.events)
    for secret in (KEY, TOKEN, SECRET, "sk-of-the-environment"):
        assert secret not in seen
    assert "a library that prints" in gateway.read("errors")


@pytest.mark.parametrize(
    ("status", "words"),
    [(401, "拒绝了 API Key"), (429, "额度已用完"), (400, "模型服务出错")],
)
def test_the_bar_says_in_chinese_why_the_model_failed(
    launch, recognizer, status: int, words: str
) -> None:
    recognizer.status = status
    gateway = launch("requests-are-routed")
    gateway.begin()
    gateway.tell("bar.pipe", '{"type": "bar_text", "text": "hello"}')
    wait_for(lambda: '"type": "error"' in gateway.read("bar.events"))
    (sentence,) = bar_errors(gateway)
    assert words in sentence and "Error" not in sentence
    assert f"{LOG_PREFIX}HTTPStatusError" in gateway.read("errors")
    assert str(status) in gateway.read("errors")
    assert KEY not in gateway.read("errors")


def test_captions_by_voice_and_by_text_while_held(launch, recognizer) -> None:
    recognizer.caption_reply = "show"
    recognizer.transcript = "帮我加个字幕吧。"
    gateway = launch("requests-are-routed")
    gateway.begin()
    speaking = gateway.folder / "speaking"
    speaking.touch()
    gateway.send(mic=True)
    wait_for(gateway.mics)
    time.sleep(0.5)
    speaking.unlink()
    wait_for(lambda: {"event": "captions", "action": "show"} in gateway.events)
    gateway.send(hold=True)
    gateway.send(mic=False)
    wait_for(lambda: gateway.mics() == [True, False])
    for text, action in [
        ("把字幕移到屏幕上方", "top"),
        ("挡住脸了，挪到底下。", "bottom"),
        ("关闭字幕", "hide"),
    ]:
        recognizer.caption_reply = action
        gateway.tell("bar.pipe", json.dumps({"type": "bar_text", "text": text}))
        wait_for(lambda: {"event": "captions", "action": action} in gateway.events)
    assert any(
        "Requested Voxt captions: top" in request for request in recognizer.requests
    )
    wait_for(
        lambda: gateway.read("bar.events").count('"type": "captions_requested"') == 4
    )
    assert '"type": "done"' not in gateway.read("bar.events")
    assert [e["action"] for e in gateway.events if e["event"] == "captions"] == [
        "show",
        "top",
        "bottom",
        "hide",
    ]
    assert gateway.mics() == [True, False]
    assert not bar_errors(gateway)


def test_a_hold_drops_what_was_said_and_hears_nothing(launch, recognizer) -> None:
    recognizer.may_reply.clear()
    gateway = launch()
    gateway.begin()
    speaking = gateway.folder / "speaking"
    speaking.touch()
    gateway.send(mic=True)
    wait_for(gateway.mics)
    time.sleep(0.5)
    speaking.unlink()
    # The utterance is with the recognizer when the hold starts, and more is said.
    wait_for(lambda: recognizer.heard)
    time.sleep(0.8)
    gateway.send(hold=True)
    wait_for(lambda: "no_speech" in gateway.read("bar.events"))
    recognizer.may_reply.set()
    speaking.touch()
    time.sleep(1)
    heard = len(recognizer.heard)
    # The end of the hold is in the middle of a word; only what follows counts.
    speaking.unlink()
    time.sleep(0.3)
    gateway.send(hold=False)
    time.sleep(1.2)
    assert len(recognizer.heard) == heard
    assert "heard" not in gateway.read("gateway.log")
    assert gateway.mics() == [True]
    speaking.touch()
    time.sleep(0.5)
    speaking.unlink()
    wait_for(lambda: "heard hello" in gateway.read("gateway.log"))


def test_a_hold_drops_a_sentence_in_the_middle(launch, recognizer) -> None:
    gateway = launch()
    gateway.begin()
    speaking = gateway.folder / "speaking"
    speaking.touch()
    gateway.send(mic=True)
    wait_for(lambda: "speech_started" in gateway.read("bar.events"))
    gateway.send(hold=True)
    wait_for(lambda: "speech_stopped" in gateway.read("bar.events"))
    speaking.unlink()
    time.sleep(0.2)
    gateway.send(hold=False)
    time.sleep(1.2)
    assert recognizer.heard == []


def test_a_hold_keeps_the_microphone_as_it_is(launch) -> None:
    gateway = launch()
    gateway.begin()
    gateway.send(hold=True)
    # Note (Jiaxin Deng): the icon has a pipe of its own, so its press could overtake the hold. The answer comes after it.
    gateway.send(mic=False)
    wait_for(lambda: gateway.mics() == [False])
    gateway.press("toggle_mic")
    gateway.send(mic=True)
    wait_for(lambda: gateway.mics() == [False, False])
    assert gateway.read("microphone.pid") == ""
    gateway.send(hold=False)
    time.sleep(0.5)
    assert gateway.mics() == [
        False,
        False,
    ], "a press during the hold opened it afterwards"
    gateway.press("toggle_mic")
    wait_for(lambda: gateway.mics() == [False, False, True])
    gateway.send(hold=True)
    gateway.press("toggle_mic")
    wait_for(lambda: gateway.mics() == [False, False, True, False])
    gateway.send(hold=False)
    time.sleep(0.5)
    assert gateway.mics() == [False, False, True, False]


def test_escape_stops_no_task_and_the_shortcut_does(launch) -> None:
    """Esc closes many things on a Mac, and ended the task with them."""
    gateway = launch()
    gateway.begin()
    gateway.hold_a_key()
    gateway.send(hold=True)
    time.sleep(0.3)
    assert "task ended" not in gateway.read("gateway.log")
    gateway.tell("keys.pipe", "escape")
    time.sleep(0.5)
    assert "task ended" not in gateway.read("gateway.log")
    gateway.send(stop=True)
    wait_for(lambda: "task ended" in gateway.read("gateway.log"))
    assert gateway.read("events").split().count(KEY_UP) == 2
    assert gateway.process.poll() is None


def test_escape_stops_a_task_only_if_it_is_the_stop_key(launch) -> None:
    gateway = launch()
    gateway.begin()
    gateway.send(stop_keys="F6")
    wait_for(lambda: '"keys": "F6"' in gateway.read("bar.events"))
    gateway.hold_a_key()
    gateway.tell("keys.pipe", "escape")
    time.sleep(0.5)
    assert "task ended" not in gateway.read("gateway.log")
    gateway.send(stop=True)
    wait_for(lambda: gateway.read("gateway.log").count("task ended") == 1)
    gateway.send(stop_keys="Esc")
    wait_for(lambda: '"keys": "Esc"' in gateway.read("bar.events"))
    gateway.hold_a_key()
    gateway.tell("keys.pipe", "escape")
    wait_for(lambda: gateway.read("gateway.log").count("task ended") == 2)


def test_one_shortcut_stops_a_task_or_turns_on_the_microphone(launch) -> None:
    gateway = launch()
    gateway.begin()
    gateway.hold_a_key()
    gateway.send(stop_or_mic=True)
    wait_for(lambda: "task ended" in gateway.read("gateway.log"))
    wait_for(lambda: gateway.mics() == [False])
    assert gateway.read("microphone.pid") == ""
    gateway.send(stop_or_mic=True)
    wait_for(lambda: gateway.mics() == [False, True])


@pytest.mark.parametrize(
    ("modes", "action", "code"),
    [
        ("", "x", 0),
        ("", "crash", 1),
        ("bar-crashes-at-start", "", 3),
    ],
)
def test_the_exit_code_tells_the_user_from_a_failure(
    launch, modes: str, action: str, code: int
) -> None:
    gateway = launch(modes)
    if action:
        gateway.begin()
        gateway.send(mic=True)
        wait_for(gateway.mics)
        gateway.hold_a_key()
    if action == "x":
        gateway.press("end")
    elif action == "crash":
        gateway.tell("bar.pipe", "crash")
    assert gateway.process.wait(20) == code
    assert gateway.children_are_gone()
    if action:
        assert gateway.read("events").split().count(KEY_UP) == 2
        assert gateway.mics() == [True, False]
    else:
        assert gateway.events == []
        assert "the bar did not start" in gateway.read("errors")


@pytest.mark.parametrize(
    "modes",
    [
        "",
        "microphone-hangs",
        "bar-hangs microphone-hangs",
        "bar-hangs microphone-hangs audio-reader-closed",
    ],
)
@pytest.mark.parametrize("ending", ["input", "signal"])
def test_the_end_releases_keys_and_closes_the_bar_and_the_microphone(
    launch, modes: str, ending: str
) -> None:
    gateway = launch(modes)
    gateway.begin()
    gateway.send(mic=True)
    wait_for(gateway.mics)
    gateway.hold_a_key()
    started = time.monotonic()
    if ending == "input":
        gateway.process.stdin.close()
    else:
        gateway.process.terminate()
    wait_for(lambda: gateway.read("events").split().count(KEY_UP) == 2, 1)
    assert gateway.process.wait(20) == (0 if ending == "input" else -signal.SIGTERM)
    assert time.monotonic() - started < 4
    assert gateway.children_are_gone()


@pytest.mark.parametrize("ending", ["x", "input"])
def test_a_new_start_knows_nothing_of_the_last_conversation(
    launch, recognizer, tmp_path: Path, ending: str
) -> None:
    def ask(gateway: Gateway, text: str) -> str:
        """The request for the router, which has the session's memory in it."""
        failed = '"type": "error"'
        failures = gateway.read("bar.events").count(failed)
        gateway.tell("bar.pipe", json.dumps({"type": "bar_text", "text": text}))
        asked = f'The user now says: \\"{text}'
        found = wait_for(
            lambda: [request for request in recognizer.requests if asked in request]
        )
        # The task cannot see a screen here, so it fails, and the bar can be asked again.
        wait_for(lambda: gateway.read("bar.events").count(failed) > failures)
        return found[0]

    first = launch("requests-are-routed")
    first.begin()
    assert "blue door" not in ask(first, "hello")
    ask(first, "remember the blue door")
    assert "blue door" in ask(first, "what did I say")
    if ending == "x":
        first.press("end")
    else:
        first.process.stdin.close()
    assert first.process.wait(20) == 0

    second = launch("requests-are-routed")
    second.begin()
    recognizer.requests.clear()
    request = ask(second, "what did I say")
    assert "blue door" not in request and "hello" not in request
    logs = tmp_path / "session-logs"
    assert not any(path.is_file() for path in logs.rglob("*"))


@pytest.mark.parametrize("modes", ["bar-is-mute", "bar-is-mute bar-hangs"])
def test_the_end_of_input_during_the_start_ends_it(launch, modes: str) -> None:
    gateway = launch(modes)
    wait_for(lambda: gateway.read("bar.pid"))
    started = time.monotonic()
    gateway.process.stdin.close()
    assert gateway.process.wait(20) == 0
    assert time.monotonic() - started < 4
    assert gateway.events == []
    assert gateway.children_are_gone()


def test_a_bar_inside_an_app_writes_no_bytecode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for is_isolated, options in ((1, ["-I", "-B"]), (0, [])):
        flags = SimpleNamespace(isolated=is_isolated)
        monkeypatch.setattr(child_process, "sys", SimpleNamespace(flags=flags))
        assert child_process.interpreter_options() == options


def test_a_built_microphone_is_used_without_a_compiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    built = tmp_path / "sglive-native-mic"
    built.touch()
    monkeypatch.setattr(native_client, "__file__", str(tmp_path / "native_client.py"))
    monkeypatch.setattr(native_client, "NATIVE_CAPTURE_HELPER", None)
    client = native_client.NativeDesktopClient("ws://127.0.0.1:1/ws")
    assert asyncio.run(client.microphone_executable()) == str(built)
