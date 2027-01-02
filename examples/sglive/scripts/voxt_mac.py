#!/usr/bin/env python3
"""Run tasks of the installed Voxt with SGLive on this Mac: python3 scripts/voxt_mac.py --help."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import io
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv-voxt"
PACKAGES = (
    "playwright>=1.49",
    "httpx>=0.27",
    "fastapi>=0.115",
    "pydantic>=2.7",
    "uvicorn[standard]>=0.30",
    "websockets>=13",
    "pillow>=10",
    "pyyaml>=6",
    "anthropic>=1",
    "pyobjc-framework-Cocoa>=10.3",
    "pyobjc-framework-Quartz>=10.3",
    "pyobjc-framework-ApplicationServices>=10.3",
    "pyobjc-framework-ScreenCaptureKit>=10.3",
)
APPS = ("/Applications/Voxt SGLive.app", "/Applications/Voxt.app")
# The name of the variable that Voxt reads is in the executable of every Voxt that can use SGLive.
SGLIVE_MARK = b"VOXTNEW_SGLIVE"
DOWNLOADS = "https://github.com/sgl-project/sglang-omni/releases"
CLAUDE_URL = "https://api.anthropic.com/v1"
FIRST_PORT = 8900
START_S = 60
STOP_S = 10
ROUTER, VISION = "The model that sorts requests", "The model that sees the screen"
# All that Voxt gets of this terminal, where a key can be in any other variable.
FOR_VOXT = ("HOME", "LANG", "LOGNAME", "PATH", "TMPDIR", "USER")


class Refused(Exception):
    """Something the user has to change first; the message says what."""


def find_app(chosen: str | None) -> Path:
    paths = [Path(chosen).expanduser()] if chosen else [Path(path) for path in APPS]
    found = [path for path in paths if (path / "Contents/MacOS").is_dir()]
    if not found:
        raise Refused(
            f"No Voxt at {' or '.join(map(str, paths))}. Install the newest beta for "
            f"Mac from {DOWNLOADS}, or pass --app with its path."
        )
    for path in found:
        if any(
            SGLIVE_MARK in program.read_bytes()
            for program in (path / "Contents/MacOS").iterdir()
            if program.is_file()
        ):
            return path
    raise Refused(
        f"{found[0]} is too old to use SGLive. Install the newest beta for Mac from "
        f"{DOWNLOADS}: voxt-v2.2.1-beta.20261224.294 or newer, better .298 or newer, "
        "and not the one for Windows. "
        "This script never updates Voxt by itself."
    )


def running_voxts(listing: str) -> list[str]:
    """The Voxt apps among the paths that ps shows, whatever folder they are in."""
    apps = re.findall(r"^(.*/Voxt[^/]*\.app)/Contents/MacOS/[^/]+$", listing, re.M)
    return sorted({app.strip() for app in apps})


def require_closed_voxt() -> None:
    listing = subprocess.run(
        ["ps", "-axo", "comm="], capture_output=True, text=True, check=True
    )
    if apps := running_voxts(listing.stdout):
        raise Refused(
            f"Voxt is open ({', '.join(apps)}). Quit it from its menu bar icon, then "
            "run this again. Voxt reads the address of SGLive only when it starts."
        )


def ready_environment() -> Path:
    """The Python of an environment that holds PACKAGES, made on the first run and after a change of the list."""
    python = VENV / "bin/python"
    mark = VENV / "packages"
    wanted = hashlib.sha256("\n".join(PACKAGES).encode()).hexdigest()
    if python.exists() and mark.exists() and mark.read_text() == wanted:
        return python
    print("Installing the packages of SGLive. The first time takes a few minutes…")
    uv = shutil.which("uv")
    if uv:
        make = [uv, "venv", "--quiet", "--clear", "--python", "3.12", str(VENV)]
        install = [uv, "pip", "install", "--quiet", "--python", str(python)]
    elif sys.version_info >= (3, 11):
        make = [sys.executable, "-m", "venv", "--clear", str(VENV)]
        install = [str(python), "-m", "pip", "install", "--quiet"]
    else:
        raise Refused(
            f"SGLive needs Python 3.11 or newer, and this is {sys.version.split()[0]}. "
            "Install uv (https://docs.astral.sh/uv/) or a newer Python, then run this again."
        )
    try:
        subprocess.run(make, check=True)
        subprocess.run([*install, *PACKAGES], check=True)
    except subprocess.CalledProcessError as error:
        raise Refused("The packages could not be installed; see above.") from error
    mark.write_text(wanted)
    return python


def is_claude(model: str) -> bool:
    return model.startswith("claude-")


def model_settings(arguments: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    """The launch arguments of the gateway, and its environment, the only place that holds the key."""
    model = arguments.model or input("Model that can see pictures: ").strip()
    if not model:
        raise Refused("A model is needed. The page docs/voxt-mac.md has examples.")
    address = arguments.base_url or (CLAUDE_URL if is_claude(model) else "")
    address = address or input("Address of the model service, up to /v1: ").strip()
    address = address.rstrip("/")
    try:
        parts = urlsplit(address)
        is_web = parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        is_web = False
    if not is_web:
        # Not repeated here: it can be a key, entered at the wrong question.
        raise Refused("The address must be like https://host/v1.")
    if parts.username or parts.password or parts.query:
        raise Refused("Put the key in SGLIVE_API_KEY, not in the address.")
    router = arguments.router_model or model
    key = os.environ.get("SGLIVE_API_KEY")
    if key is None:
        key = getpass.getpass("API key (not shown; press Return if there is none): ")
    key = key.strip()
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(
            ("ANTHROPIC_", "EXECUTOR_", "VISION_", "TTS_", "SGLIVE_")
        )
    }
    if key:
        environment["EXECUTOR_API_KEY"] = key
    if is_claude(model):
        environment["ANTHROPIC_API_KEY"] = key
        environment["ANTHROPIC_BASE_URL"] = address.removesuffix("/v1")
    launch = [
        "--desktop",
        # Note (Jiaxin Deng): Kimi 3 told all of five new mails in 4 of 5 runs with notes, and in none without.
        "--executor-notes",
        *("--executor-base-url", address, "--executor-model", router),
        *("--vision-model", model),
    ]
    for name in ("router_reasoning", "vision_reasoning"):
        if value := getattr(arguments, name):
            flag = name.replace("router", "executor").replace("_", "-")
            launch += [f"--{flag}", value]
    return launch, environment


def free_port() -> int:
    """8900 as in the documentation, or any other while a gateway or something else has it."""
    for port in (FIRST_PORT, 0):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                print(f"Port {port} is in use, so SGLive takes another one.")
                continue
            return probe.getsockname()[1]
    raise Refused("No free port on this Mac.")


def launching_app() -> str:
    """The app that macOS asks about, because this script and the gateway run inside it."""
    names = {
        "Apple_Terminal": "Terminal",
        "iTerm.app": "iTerm",
        "vscode": "the editor of this terminal, such as Visual Studio Code",
    }
    program = os.environ.get("TERM_PROGRAM", "")
    return names.get(program, program or "the app that this terminal is in")


def missing_permissions() -> list[str]:
    """Reads the permissions without asking for them, so no dialog opens."""
    import ApplicationServices as AX
    import Quartz as Q

    granted = {
        "Accessibility": AX.AXIsProcessTrusted(),
        "Screen & System Audio Recording": Q.CGPreflightScreenCaptureAccess(),
        "Input Monitoring": Q.CGPreflightListenEventAccess(),
    }
    return [name for name, is_granted in granted.items() if not is_granted]


async def ask_models() -> None:
    """One small request to each model, exactly as the gateway sends them, with a white picture."""
    import anthropic
    import httpx
    from gateway.executor.requests import data_url
    from gateway.router import route_request
    from gateway.session.gateway import Gateway
    from PIL import Image

    gateway = Gateway()

    async def ignore(event: dict) -> None:
        return None

    async def refuse(action: dict) -> bool:
        return False

    try:
        router = gateway.make_executor(False, ignore, refuse)
        step = ROUTER
        await route_request(
            *(gateway.http, router.base_url, router.model),
            *("Nothing to do yet.", [], "", "", router.reasoning),
        )
        vision = gateway.make_executor(True, ignore, refuse)
        step = VISION
        picture = io.BytesIO()
        Image.new("RGB", (640, 400), "white").save(picture, "JPEG")
        image = data_url(picture.getvalue())
        async for _ in vision.deltas(gateway.http, image, "Nothing to do yet."):
            break
    except httpx.HTTPStatusError as error:
        raise Refused(explain(step, error.response.status_code)) from None
    except anthropic.APIStatusError as error:
        raise Refused(explain(step, error.status_code)) from None
    except (httpx.HTTPError, anthropic.APIError) as error:
        raise Refused(f"{step}: no connection ({type(error).__name__}).") from None
    except ValueError as error:
        raise Refused(f"{step}: the reply cannot be read ({error}).") from None
    finally:
        await gateway.http.aclose()


def explain(step: str, status: int) -> str:
    """What to change, for a status of the service."""
    # Note (Jiaxin Deng): never the body of the reply, some services repeat a part of the key in it.
    reasons = {
        400: "the service does not accept what SGLive sends. "
        + ("Can this model see pictures?" if step == VISION else "Try another one."),
        401: "the key is wrong or missing.",
        403: "the key may not use this model.",
        404: "the address or the name of the model is wrong.",
        429: "the limit or the credit of the key is used up.",
    }
    return f"{step}: {reasons.get(status, 'the service failed.')} (HTTP {status})"


def check() -> int:
    """Runs inside the new environment, with the settings of the gateway as arguments."""
    sys.path.insert(0, str(ROOT))
    from gateway import config

    if missing := missing_permissions():
        app = launching_app()
        print(
            f"macOS does not let {app} use: {', '.join(missing)}.\n"
            "Open System Settings → Privacy & Security, turn it on there under each of "
            f"these names (add {app} with + if it is not in the list), then quit {app} "
            "completely, open it again and run this script again.",
            file=sys.stderr,
        )
        return 1
    config.settings = config.from_command_line(sys.argv[2:])
    try:
        asyncio.run(ask_models())
    except Refused as problem:
        print(f"The model does not work yet. {problem}", file=sys.stderr)
        return 1
    return 0


def is_up(port: int) -> bool:
    # A proxy in the environment does not reach this Mac.
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with direct.open(f"http://127.0.0.1:{port}/metrics", timeout=2):
            return True
    except (urllib.error.URLError, OSError):
        return False


def stop(gateway: subprocess.Popen) -> None:
    """Ends only the gateway that this script started, with time to let go of held keys."""
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.SIG_IGN)
    if gateway.poll() is None:
        gateway.terminate()
        try:
            gateway.wait(STOP_S)
        except subprocess.TimeoutExpired:
            gateway.kill()
            gateway.wait()


def interrupt(number: int, frame: object) -> None:
    raise KeyboardInterrupt


def run(app: Path, python: Path, launch: list[str], environment: dict[str, str]) -> int:
    log = Path(tempfile.mkdtemp(prefix="sglive-voxt-")) / "gateway.log"
    port = free_port()
    command = [str(python), "-m", "gateway", "--host", "127.0.0.1", "--port", str(port)]
    command += ["--no-status-bar", *launch]
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, interrupt)
    with log.open("w") as output:
        # A session of its own, so that Control-C reaches the gateway only through stop().
        gateway = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + START_S
        while not is_up(port):
            if gateway.poll() is not None or time.monotonic() > deadline:
                end = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
                raise Refused(f"SGLive did not start. The end of {log}:\n{end}")
            time.sleep(0.2)
        address = f"ws://127.0.0.1:{port}/ws"
        opened = ["open", "--env", f"VOXTNEW_SGLIVE={address}", str(app)]
        shared = {name: os.environ[name] for name in FOR_VOXT if name in os.environ}
        if subprocess.run(opened, env=shared).returncode:
            raise Refused(f"macOS could not open {app}; see above.")
        print(
            f"Voxt is open with SGLive ({address}).\n"
            "Turn on Tasks in Settings → Experimental of Voxt, and choose a shortcut in "
            "Settings → Tasks: there is none at first. Bring the app to work in to the front, "
            "press the shortcut and speak, or type the task on the Tasks page. All tasks go "
            "to SGLive until you quit Voxt and open it as usual.\n"
            "A click, a key or scrolling of yours stops a task. Control-C here stops SGLive.\n"
            f"Its log is {log}."
        )
        code = gateway.wait()
        raise Refused(f"SGLive ended by itself (code {code}). See {log}.")
    except KeyboardInterrupt:
        print(
            "\nStopping SGLive. Quit Voxt and open it again to use it without SGLive."
        )
        return 0
    finally:
        stop(gateway)


def parse(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start SGLive on this Mac and open the installed Voxt with it.",
        epilog="The API key comes from SGLIVE_API_KEY, or is asked for without showing it.",
    )
    parser.add_argument("--app", help="path of Voxt (default: in /Applications)")
    add = parser.add_argument
    add("--base-url", default=os.environ.get("SGLIVE_BASE_URL"), help="up to /v1")
    add("--model", default=os.environ.get("SGLIVE_MODEL"), help="must see pictures")
    add("--router-model", help="a faster model to sort requests (default: --model)")
    add("--router-reasoning", help="reasoning effort of the router, such as none")
    add("--vision-reasoning", help="reasoning effort of --model, such as low")
    parsed, unknown = parser.parse_known_args(arguments)
    if unknown:
        # Without the values, one of which can be a key.
        parser.error("unknown option; see --help. The key is no option.")
    return parsed


def main() -> int:
    arguments = parse(sys.argv[1:])
    try:
        if sys.platform != "darwin":
            raise Refused("This script is for a Mac.")
        app = find_app(arguments.app)
        require_closed_voxt()
        launch, environment = model_settings(arguments)
        python = ready_environment()
        print("Checking the permissions and the model…")
        checked = subprocess.run(
            [str(python), __file__, "--check", *launch], env=environment, cwd=ROOT
        )
        if checked.returncode:
            return checked.returncode
        # Installing takes minutes, in which Voxt can have been opened.
        require_closed_voxt()
        return run(app, python, launch, environment)
    except Refused as problem:
        print(problem, file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print()
        return 1


if __name__ == "__main__":
    sys.exit(check() if sys.argv[1:2] == ["--check"] else main())
