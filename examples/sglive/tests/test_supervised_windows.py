"""--supervised --desktop on Windows: real processes, with stand-ins for the desktop and the bar."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from websockets.sync.client import connect

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows")
ROOT = Path(__file__).parents[1]
KEY = "sk-test-key-of-the-user"
TOKEN = "test-token-0123456789-0123456789"
GATEWAY = """
import asyncio, os, sys, time
from gateway import config, supervised
config.settings = config.from_command_line(["--supervised", "--desktop"])
from gateway.desktop import windows
from PIL import Image
from stand_in_bar import MODE, log

class Controller:
    position = (0, 0)

    def press(self, button):
        log(f"press {button}")

    def release(self, button):
        log(f"release {button}")

class Listener:
    def stop(self):
        log("listener stopped")

class Screen:
    @staticmethod
    def grab():
        if MODE == "no-screen":
            raise RuntimeError("无法读取屏幕\\ud83d")
        return Image.new("RGB", (1280, 800))

windows.mouse.Controller = windows.keyboard.Controller = Controller
windows.ImageGrab = Screen
class Listeners(tuple):
    bar = None

windows.on_physical_input = lambda callback: Listeners((Listener(),))
windows.DesktopPage.leave_system_prompts = lambda page: None
windows.DesktopPage.foreground = lambda page: 0
windows.DRAG_STEP_COUNT = 100000
from gateway.session import bar_control
from gateway.session.gateway import Gateway
bar_control.BAR_MODULE = "stand_in_bar"

async def get_stuck():
    await asyncio.sleep(0.3)
    log("stuck")
    time.sleep(60)

def start_text(self, *arguments):
    self.task = asyncio.create_task(self.tabs.page.mouse.drag(1, 1, 9, 9))
    if MODE == "stuck":
        self.stuck = asyncio.create_task(get_stuck())

Gateway.start_text = start_text
supervised.EXIT_LIMIT_S = 1 if MODE == "stuck" else 10
sys.exit(supervised.run())
"""
BAR = """
import json, os, sys
MODE = os.environ["STAND_IN_MODE"]

def log(line):
    with open(os.environ["STAND_IN_LOG"], "a") as file:
        file.write(line + "\\n")

if __name__ == "__main__":
    print("a line of the bar", flush=True)
    log("bar has a key" if "EXECUTOR_API_KEY" in os.environ else "bar has no key")
    for line in sys.stdin:
        event = json.loads(line)
        if event.get("type") == "pointer_lock":
            print(json.dumps({"type": "bar_ack", "id": event["id"]}), flush=True)
    log("bar ended")
"""


class Supervised:
    def __init__(self, folder: Path, mode: str) -> None:
        self.log = folder / "log"
        self.log.touch()
        (folder / "stand_in_bar.py").write_text(BAR, "utf-8")
        pipe = subprocess.PIPE
        self.process = subprocess.Popen(
            [sys.executable, "-c", GATEWAY],
            cwd=ROOT,
            stdin=pipe,
            stdout=pipe,
            stderr=pipe,
            bufsize=0,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env={
                **os.environ,
                # What a pipe has on a Chinese Windows, also where these tests run on another one.
                "PYTHONUTF8": "0",
                "PYTHONIOENCODING": "gbk",
                "PYTHONPATH": os.pathsep.join((str(ROOT), str(folder))),
                "STAND_IN_LOG": str(self.log),
                "STAND_IN_MODE": mode,
            },
        )
        line = json.dumps({"token": TOKEN, "key": KEY})
        self.process.stdin.write(line.encode() + b"\n")

    def lines(self) -> list[str]:
        return self.log.read_text().splitlines()

    def wait_for(self, line: str) -> None:
        end = time.monotonic() + 15
        while line not in self.lines():
            assert time.monotonic() < end, self.lines()
            time.sleep(0.02)

    @contextmanager
    def drag(self) -> Iterator[None]:
        event = json.loads(self.process.stdout.readline())
        assert event == {"event": "ready", "port": event["port"]}
        with connect(
            f"ws://127.0.0.1:{event['port']}/ws",
            additional_headers={"Authorization": f"Bearer {TOKEN}"},
            proxy=None,
        ) as socket:
            socket.send(json.dumps({"type": "text", "text": "drag it"}))
            self.wait_for("press Button.left")
            yield

    def crash(self) -> None:
        """What the gateway sees when its supervisor is gone."""
        for stream in (self.process.stdout, self.process.stderr, self.process.stdin):
            stream.close()

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        self.crash()


@pytest.fixture
def launch(tmp_path: Path) -> Iterator[Callable[[str], Supervised]]:
    gateways = []

    def start(mode: str = "") -> Supervised:
        gateways.append(Supervised(tmp_path, mode))
        return gateways[-1]

    yield start
    for gateway in gateways:
        gateway.close()


def test_a_crash_of_the_supervisor_ends_the_drag_and_the_bar(launch) -> None:
    gateway = launch()
    with gateway.drag():
        gateway.wait_for("bar has no key")
        gateway.crash()
        assert gateway.process.wait(9) == 0
    gateway.wait_for("bar ended")
    assert gateway.lines().count("release Button.left") == 1
    assert "listener stopped" in gateway.lines()


def test_what_the_bar_prints_is_not_an_event(launch) -> None:
    gateway = launch()
    with gateway.drag():
        gateway.wait_for("bar has no key")
        gateway.process.stdin.close()
        assert gateway.process.wait(9) == 0
    assert gateway.process.stdout.read() == b""


def test_a_stuck_gateway_lets_go_of_the_mouse_before_it_is_ended(launch) -> None:
    """After a crash no other program is left that could release the button."""
    gateway = launch("stuck")
    with gateway.drag():
        gateway.wait_for("stuck")
        assert "release Button.left" not in gateway.lines()
        gateway.crash()
        assert gateway.process.wait(9) == 4
    assert "release Button.left" in gateway.lines()


def test_the_errors_are_utf_8_in_every_language_of_windows(launch) -> None:
    gateway = launch("no-screen")
    assert gateway.process.wait(30) == 3
    errors = gateway.process.stderr.read().decode("utf-8")
    # Half of a character pair, which a recognizer can return, is still shown.
    assert "无法读取屏幕\\ud83d" in errors and "Logging error" not in errors
