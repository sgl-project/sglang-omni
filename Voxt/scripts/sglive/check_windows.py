"""Checks that an SGLive runtime for Windows works where it is. scripts/build-sglive-windows.sh runs it with its Python.

Everything that --desktop needs loads, and the gateway starts, says so, and ends with its input. It shows no window,
opens no microphone, reads no screen and hooks no key. Stand-ins take the place of what does.
"""

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

UNUSED = "http://127.0.0.1:9/v1"
START_SECONDS = 60
END_SECONDS = 15
# Only these variables: the release build has secrets in others.
NEEDED = ("SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA")
LOAD = """
from gateway import config
config.settings = config.from_command_line(["--desktop", "--no-status-bar"])
import tkinter
import gateway.server, gateway.desktop.windows, gateway.desktop.uia
from gateway.bar.windows import TextField

# Tcl alone and the presence of tk.tcl do not exercise Tk's theme scripts.
root = tkinter.Tk()
try:
    root.withdraw()
    field = TextField(root, 1.0)
    field.entry.insert("1.0", "Windows input")
    root.update_idletasks()
    if field.text() != "Windows input":
        raise RuntimeError("the Windows bar lost its input")
finally:
    root.destroy()
"""
DESKTOP = """
import sys
from gateway import config, supervised
config.settings = config.from_command_line()
from gateway import server
class Listener:
    def stop(self): pass
class StandInBar:
    is_open = True
    process = type("Child", (), {"poll": lambda self: None, "pid": 0})()
    async def lock_pointer(self): return 1
    def unlock_pointer(self, number): assert number == 1
    def send(self, event): pass
    def close(self): self.is_open = False
class Page:
    def __init__(self, *arguments): pass
    def initial_pointer(self): return {}
server.on_physical_input = lambda callback: (Listener(),)
server.DesktopPage = Page
server.gateway.start_bar = lambda: setattr(server.gateway, "bar", StandInBar())
sys.exit(supervised.run())
"""


def command(*arguments: str) -> list[str]:
    return [sys.executable, "-I", "-B", *arguments]


def environment() -> dict[str, str]:
    values = {name: os.environ[name] for name in NEEDED if name in os.environ}
    return {**values, "PATH": os.path.join(os.environ["SYSTEMROOT"], "System32")}


def start_and_end(*arguments: str) -> None:
    services = ["--executor-base-url", UNUSED, "--asr-base-url", UNUSED]
    with tempfile.TemporaryFile() as errors:
        gateway = subprocess.Popen(
            command(*arguments, "--supervised", *services),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            env=environment(),
        )
        first = json.dumps({"token": secrets.token_hex(16)}) + "\n"
        gateway.stdin.write(first.encode())
        gateway.stdin.flush()
        try:
            ready = read_line(gateway)
            output, _ = gateway.communicate(timeout=END_SECONDS)
        finally:
            gateway.kill()
        errors.seek(0)
        said = errors.read().decode("utf-8", "replace")
    if (
        gateway.returncode
        or output
        or not re.fullmatch(r'\{"event": "ready", "port": [1-9]\d*\}', ready)
    ):
        sys.exit(
            f"{said}\nthe gateway {arguments[2:]} did not start and end as it should: "
            f"exit {gateway.returncode}, output: {ready}{output!r}"
        )


def read_line(gateway: subprocess.Popen[bytes]) -> str:
    timer = threading.Timer(START_SECONDS, gateway.kill)
    timer.start()
    try:
        return gateway.stdout.readline().decode().strip()
    finally:
        timer.cancel()


def main() -> None:
    gen = Path(sys.prefix, "Lib/site-packages/comtypes/gen")
    marker = gen / "__init__.py"
    if not marker.is_file() or marker.stat().st_size:
        sys.exit("missing or nonempty comtypes package marker")
    subprocess.run(command("-c", LOAD), env=environment(), check=True)
    for package in Path(sys.prefix, "Lib/site-packages").glob("*.dist-info"):
        if not any(
            re.search(r"licen[cs]e|copying", path.name, re.IGNORECASE)
            for path in package.rglob("*")
            if path.is_file()
        ):
            sys.exit(f"{package.name} has no licence")
    start_and_end("-m", "gateway", "--client-screen")
    start_and_end("-c", DESKTOP, "--desktop", "--no-status-bar")
    # Keep the app's exact mode in the packaging check. A client-screen
    # gateway alone cannot catch a refused native client or failed handshake.
    start_and_end(
        "-c",
        DESKTOP,
        "--desktop",
        "--native-client",
        "--executor-notes",
        "--large-bar",
        "--bar-font",
        "mono",
        "--bar-theme",
        "black",
    )
    if set(gen.iterdir()) != {marker} or marker.stat().st_size:
        sys.exit("loading UI Automation modified the installed runtime")


if __name__ == "__main__":
    main()
