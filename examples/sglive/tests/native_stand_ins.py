"""The supervised gateway with SGLive's own bar, without a screen, a microphone or a permission.

python native_stand_ins.py starts it with stand-ins for the Mac. The bar and the microphone are this file as well, as
processes of their own. The folder STAND_INS has a pipe for what the test tells the bar and the gateway, and a log.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

FOLDER = Path(os.environ["STAND_INS"])
MODES = os.environ.get("STAND_IN_MODES", "").split()
LOUD, SILENT = b"\x00\x40" * 2048, bytes(4096)


def log(name: str, text: str) -> None:
    with (FOLDER / name).open("a") as file:
        file.write(f"{text}\n")


def read_pipe(name: str, on_line: Callable[[str], None]) -> None:
    def follow() -> None:
        while True:
            with (FOLDER / name).open() as pipe:
                for line in pipe:
                    on_line(line.strip())

    threading.Thread(target=follow, daemon=True).start()


def begin(name: str) -> None:
    log(f"{name}.pid", str(os.getpid()))
    log(f"{name}.environment", json.dumps(dict(os.environ)))
    if f"{name}-hangs" in MODES:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)


def run_bar() -> None:
    begin("bar")
    if "bar-crashes-at-start" in MODES:
        sys.exit(1)

    def say(line: str) -> None:
        if line == "crash":
            os._exit(1)
        else:
            print(line, flush=True)

    read_pipe("bar.pipe", say)
    for line in sys.stdin:
        event = json.loads(line)
        log("bar.events", line.strip())
        if event["type"] == "pointer_lock" and "bar-is-mute" not in MODES:
            say(json.dumps({"type": "bar_ack", "id": event["id"]}))
    while "bar-hangs" in MODES:
        time.sleep(1)


def run_microphone() -> None:
    begin("microphone")
    log("microphone.raw", str("--no-voice-processing" in sys.argv))
    if "microphone-fails" in MODES:
        print("ERROR no input device", file=sys.stderr, flush=True)
        return
    print("READY", file=sys.stderr, flush=True)
    while True:
        try:
            os.write(1, LOUD if (FOLDER / "speaking").exists() else SILENT)
        except BrokenPipeError:
            if "microphone-hangs" not in MODES:
                return
        time.sleep(0.02)


def replace_the_mac() -> None:
    import Quartz as Q
    from gateway import native_client, server
    from gateway.desktop import macos_input
    from gateway.desktop.macos_input import InputMonitor
    from gateway.session import bar_control
    from gateway.session.gateway import Gateway

    class Monitor:
        def __init__(self, callback: Callable[[bool], None]) -> None:
            self.escape_stops = InputMonitor.escape_stops

            def press(key: str) -> None:
                if key != "escape" or self.escape_stops:
                    callback(key == "escape")

            read_pipe("keys.pipe", press)

        def stop(self) -> None:
            log("gateway.log", "monitor stopped")

    class Page:
        url = "desktop://macos"

        def __init__(self, monitor: Monitor, hidden_process_id: int) -> None:
            self.monitor = monitor

        async def stop_capture(self) -> None:
            pass

        def initial_pointer(self) -> dict[str, object]:
            return {}

        def foreground(self) -> str:
            return "window"

        def focus(self, target: str) -> None:
            return None

        async def title(self) -> str:
            return "a window"

        def has_open_edit(self, target: str) -> bool:
            return False

        def apps_on_other_screens(self) -> list[str]:
            return []

        def windows_on_screen(self, size: tuple[int, int]) -> str:
            return ""

        async def stop_capture(self, generation: int | None = None) -> None:
            return None

    async def microphone_executable(client: native_client.NativeDesktopClient) -> str:
        return str(FOLDER / "microphone")

    async def hold_a_key() -> None:
        try:
            await macos_input.hold("w+a", 60000, lambda: None)
        finally:
            log("gateway.log", "task ended")

    def start_text(gateway: Gateway, text: str, received: float) -> None:
        log("gateway.log", f"text {text}")
        gateway.task = asyncio.create_task(hold_a_key())

    async def route_utterance(
        gateway: Gateway, text: str, since: float, final: asyncio.Event, **_: object
    ) -> None:
        await final.wait()
        log("gateway.log", f"heard {text}")

    macos_input.post = lambda event: log("events", str(Q.CGEventGetType(event)))
    native_client.NativeDesktopClient.microphone_executable = microphone_executable
    if "audio-reader-closed" in MODES:
        # A disconnected socket ends read_audio before the microphone stops.
        async def disconnected(client: native_client.NativeDesktopClient) -> None:
            return

        native_client.NativeDesktopClient.read_audio = disconnected
    else:
        pass
    server.InputMonitor, server.DesktopPage = Monitor, Page
    locale = SimpleNamespace(preferredLanguages=lambda: ["zh-Hans-US"])
    server.Foundation = SimpleNamespace(NSLocale=locale)
    bar_control.BAR_MODULE = "tests.native_stand_ins"
    if "requests-are-routed" not in MODES:
        Gateway.start_text, Gateway.route_utterance = start_text, route_utterance
    print("a library that prints", flush=True)


def run_gateway() -> int:
    from gateway import config, supervised

    config.settings = config.from_command_line(sys.argv[1:])

    class Server(supervised.SupervisedServer):
        def __init__(self, *arguments: object) -> None:
            # Not before: the gateway reads the first line's settings when it is imported.
            replace_the_mac()
            super().__init__(*arguments)

    supervised.SupervisedServer = Server
    return supervised.run()


if __name__ == "__main__":
    if "--controls" in sys.argv:
        run_bar()
    elif "--microphone" in sys.argv:
        run_microphone()
    else:
        sys.exit(run_gateway())
