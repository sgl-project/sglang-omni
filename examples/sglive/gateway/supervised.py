"""The gateway as a child of another program, behind --supervised: secrets in and life by standard input."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import sys
import threading
import time
from io import FileIO
from types import ModuleType
from typing import Literal

# Loading these takes most of a start. gateway.server needs them after the start line, which Voxt sends to a process that already waits for it.
import anthropic  # noqa: F401
import playwright.async_api  # noqa: F401
import uvicorn
from fastapi import FastAPI
from gateway import config
from gateway.child_process import is_credential
from gateway.model_profiles import model_profile
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.datastructures import Headers
from starlette.types import Receive, Scope, Send

if sys.platform == "darwin":
    import ApplicationServices  # noqa: F401
    import ScreenCaptureKit  # noqa: F401

HOST = "127.0.0.1"
STDIN, STDOUT, STDERR = 0, 1, 2
MAX_LINE_BYTES = 65536
# No spaces or line breaks: an HTTP library names a header it refuses, with the key in it, in its error.
SECRET = r"^[\x21-\x7e]*$"
# Voxt waits 5 s before it sends SIGTERM, so both limits together stay below that.
CONNECTIONS_CLOSE_S = 2
EXIT_LIMIT_S = 4.5
BAR_START_S = 30
BAR_RETRY_S = 0.05
SESSION_FAILURE = 1
BAD_INPUT = 2
STARTUP_FAILURE = 3
FORCED_EXIT = 4
MEETING_ANSWER = re.compile(
    r"(?:(?:确认|确定|是的?|好的|允许(?:一次)?|同意|批准|发送|取消"
    r"|confirm|allow(?: once)?|approve|ok(?:ay)?|yes(?:,? send it)?|go ahead|send|cancel)"
    r"[\s，,。.!！?？]*)+",
    re.IGNORECASE,
)


class StartLine(BaseModel):
    """The one line of JSON that the supervisor writes to standard input."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: str = Field(min_length=32, pattern=SECRET)
    key: str = Field("", pattern=SECRET)
    request: config.RequestShape | None = None
    decision_key: str = Field("", pattern=SECRET)
    decision_request: config.RequestShape | None = None
    # Here and not an argument, because its path can hold a secret.
    asr_base_url: str | None = Field(None, pattern=r"^https?://[\x21-\x7e]+$")


class Command(BaseModel):
    """Every later line has one of these."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    mic: bool | None = None
    hold: bool | None = None
    # Another recording uses the microphone, and echo cancellation would make that one quiet.
    raw_mic: bool | None = None
    stop: Literal[True] | None = None
    # For a shortcut that both stops a task and turns the microphone on or off: the value is for the microphone.
    stop_or_mic: bool | None = None
    stop_keys: str | None = Field(None, max_length=100)
    meeting_command: str | None = Field(
        None, min_length=1, max_length=240, pattern=r"^[^\p{Cc}\p{Cf}\p{Zl}\p{Zp}]+$"
    )
    # The start is over, with the microphone open if the supervisor asked for it: the bar says so.
    started: Literal[True] | None = None

    @model_validator(mode="after")
    def validate_one(self) -> Command:
        if len(self.model_dump(exclude_none=True)) != 1:
            raise ValueError("Give one command")
        if self.meeting_command is not None:
            words = " ".join(self.meeting_command.split()).strip(" .!！。?？,，")
            if not words or MEETING_ANSWER.fullmatch(words):
                raise ValueError("Expected a meeting request")
        return self


class TokenGate:
    """Lets in only a WebSocket whose Authorization header has the token; there is no page, and there are no metrics."""

    def __init__(self, app: FastAPI, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
        elif scope["type"] == "http":
            await send({"type": "http.response.start", "status": 404, "headers": []})
            await send({"type": "http.response.body"})
        elif secrets.compare_digest(
            Headers(scope=scope).get("authorization", "").encode(), self.expected
        ):
            await self.app(scope, receive, send)
        else:
            await receive()
            # Closing before accepting makes uvicorn answer HTTP 403.
            await send({"type": "websocket.close", "code": 1008})


def read_start_line(standard_input: FileIO) -> StartLine:
    line = standard_input.readline(MAX_LINE_BYTES)
    try:
        return StartLine.model_validate_json(line)
    except ValidationError as error:
        # Only the names: the values are the secrets, and an unknown name can be one too.
        known = {
            str(item["loc"][0])
            for item in error.errors(include_input=False, include_context=False)
            if item["loc"] and item["loc"][0] in StartLine.model_fields
        }
        names = ", ".join(sorted(known)) or "not one JSON object with token and key"
        raise ValueError(f"--supervised: bad line on standard input: {names}") from None


def set_credentials(key: str, decision_key: str = "") -> None:
    """Puts the key where the model clients look for it, in place of any the supervisor had in its environment."""
    for name in list(os.environ):
        if is_credential(name):
            os.environ.pop(name)
        else:
            pass
    settings = config.settings
    os.environ["EXECUTOR_API_KEY"] = key
    os.environ["DECISION_API_KEY"] = decision_key
    if model_profile(settings.vision_model).anthropic_api:
        os.environ["ANTHROPIC_API_KEY"] = key
        os.environ["ANTHROPIC_BASE_URL"] = settings.vision_base_url.removesuffix("/v1")
    else:
        pass


class Supervisor:
    """The program that started this one: its lines on standard input, and the events it reads on standard output."""

    def __init__(self) -> None:
        # Unbuffered: a thread that waits in a buffered read holds a lock that Python needs to exit.
        self.input = FileIO(STDIN, closefd=False)
        # Standard output is for the events only, so what a library prints goes to the errors.
        self.output = os.dup(STDOUT)
        os.dup2(STDERR, STDOUT)
        # Note (Jiaxin Deng): a pipe on Windows has the code page of the system, and the supervisor reads UTF-8.
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
        self.has_ended = False

    def send(self, event: dict[str, str | int | bool]) -> None:
        try:
            os.write(self.output, json.dumps(event).encode() + b"\n")
        except OSError:
            # It crashed; the end of its input ends this program.
            pass

    def follow(self, server: SupervisedServer) -> None:
        """Runs in a thread, so that a stuck event loop cannot keep the process alive."""
        try:
            self.read_commands(server)
        finally:
            self.end(server)

    def read_commands(self, server: SupervisedServer) -> None:
        while line := self.input.readline(MAX_LINE_BYTES):
            is_whole = line.endswith(b"\n")
            while line and not line.endswith(b"\n"):
                line = self.input.readline(MAX_LINE_BYTES)
            try:
                server.receive(Command.model_validate_json(line if is_whole else b""))
            except ValueError:
                # It is not repeated: it can hold a secret that was sent at the wrong time.
                try:
                    print(
                        "--supervised: ignored a line on standard input",
                        file=sys.stderr,
                    )
                except OSError:
                    # Nobody reads the errors any more, but the lines still count.
                    pass

    def end(self, server: SupervisedServer) -> None:
        self.has_ended = True
        # A supervisor that crashed reads no more output, and a failed print must not cut the cleanup short.
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, STDOUT)
        os.dup2(null, STDERR)
        # The server closes the connection, which stops the task, which lets go of a held key or button.
        server.should_exit = True
        time.sleep(EXIT_LIMIT_S)
        try:
            server.let_go_of_mouse()
        finally:
            os._exit(FORCED_EXIT)


class SupervisedServer(uvicorn.Server):
    """Says when the gateway can be used, and passes the supervisor's commands to SGLive's own bar and microphone."""

    def __init__(
        self, application: ModuleType, supervisor: Supervisor, token: str
    ) -> None:
        super().__init__(
            uvicorn.Config(
                TokenGate(application.app, token),
                host=HOST,
                port=0,
                access_log=False,
                timeout_graceful_shutdown=CONNECTIONS_CLOSE_S,
            )
        )
        # The module gateway.server, which reads the settings when it is imported.
        self.application = application
        self.gateway = application.gateway
        self.supervisor = supervisor
        self.token = token
        self.has_own_bar = application.NATIVE_CLIENT
        self.is_ready = False
        self.is_mic_active = False
        # The supervisor asked for the microphone and has not heard yet what came of it.
        self.owes_mic_event = False
        self.wanted_mic: bool | None = None
        self.bar_shown = asyncio.Event()
        # None asks to look again at a microphone that was opening or closing when a command came.
        self.commands: asyncio.Queue[Command | None] = asyncio.Queue()
        self.session: asyncio.Task[None] | None = None

    def exit_code(self) -> int:
        if (
            not self.has_own_bar
            or self.supervisor.has_ended
            or self.gateway.closed_by_user
        ):
            return 0
        elif self.is_ready:
            return SESSION_FAILURE
        else:
            return STARTUP_FAILURE

    def receive(self, command: Command) -> None:
        if not self.has_own_bar:
            raise ValueError("Only --native-client takes commands")
        elif command.stop:
            # Past the queue: a stop does not wait for a microphone that opens or a hold that begins.
            self.loop.call_soon_threadsafe(self.gateway.on_input, True)
        elif command.meeting_command is not None:
            self.loop.call_soon_threadsafe(
                self.submit_meeting_command, command.meeting_command
            )
        elif command.stop_or_mic is not None:
            self.loop.call_soon_threadsafe(self.stop_or_set_mic, command.stop_or_mic)
        elif command.stop_keys is not None:
            self.loop.call_soon_threadsafe(
                self.gateway.set_stop_keys, command.stop_keys
            )
        else:
            self.loop.call_soon_threadsafe(self.commands.put_nowait, command)

    def submit_meeting_command(self, text: str) -> None:
        """Only the native supervisor can submit a locally reviewed meeting request."""
        gateway = self.gateway
        if (
            not self.is_ready
            or self.should_exit
            or self.supervisor.has_ended
            or not gateway.native_controls_active
            or gateway.is_working()
            or gateway.composing
            or gateway.speech
            or gateway.input_stop is not None
            or gateway.running_stop is not None
            or gateway.pending_change is not None
            or gateway.held_change is not None
            or (gateway.offer is not None and time.monotonic() < gateway.offer[1])
        ):
            return
        gateway.submit_bar_text(text.strip())

    def stop_or_set_mic(self, on: bool) -> None:
        if not self.gateway.is_working():
            self.commands.put_nowait(Command(mic=on))
            return
        self.gateway.on_input(True)
        # The supervisor expects to hear of the microphone, which stays as it is.
        if self.gateway.mic_pending:
            self.owes_mic_event = True
        else:
            self.report_mic(self.gateway.mic_active)

    def let_go_of_mouse(self) -> None:
        """For a stuck event loop, whose task cannot end its own click or drag."""
        # Only the mouse of the Windows desktop has this state.
        mouse = getattr(getattr(self.gateway.tabs, "page", None), "mouse", None)
        if getattr(mouse, "is_held", False):
            mouse.let_go()
        else:
            pass

    async def startup(self, sockets: None = None) -> None:
        self.loop = asyncio.get_running_loop()
        threading.Thread(
            target=self.supervisor.follow, args=(self,), daemon=True
        ).start()
        if self.has_own_bar:
            self.application.native_address = self.loop.create_future()
            self.application.shutdown_server = self.end_session
            self.gateway.observer = self.observe
        else:
            pass
        # After a failed start uvicorn exits with code 3 and does not come back.
        await super().startup(sockets)
        if self.has_own_bar:
            self.session = asyncio.create_task(self.run_session())
        else:
            self.announce()

    async def shutdown(self, sockets: None = None) -> None:
        if self.session is not None:
            self.session.cancel()
            await asyncio.gather(self.session, return_exceptions=True)
            # The task ends first. Then the bar gets its time to leave while the connection and the microphone close.
            await self.gateway.stop("shutdown")
            await asyncio.gather(super().shutdown(sockets), self.gateway.close_bar())
        else:
            await super().shutdown(sockets)

    @property
    def port(self) -> int:
        return self.servers[0].sockets[0].getsockname()[1]

    def announce(self) -> None:
        self.is_ready = True
        self.supervisor.send({"event": "ready", "port": self.port})

    def end_session(self, failed: bool = False) -> None:
        self.should_exit = True

    def observe(self, event: dict[str, object]) -> None:
        if event["type"] == "session_state" and event.get("native_controls") is True:
            self.bar_shown.set()
        elif event["type"] == "mic_state" and not event["pending"]:
            if event["active"] != self.is_mic_active or self.owes_mic_event:
                self.report_mic(event["active"])
            else:
                pass
            self.commands.put_nowait(None)
        elif event["type"] == "composing":
            # The supervisor has shortcuts of one letter, which must not take what the user types in the bar.
            self.supervisor.send({"event": "typing", "active": event["on"]})
        else:
            pass

    def report_mic(self, active: bool) -> None:
        self.is_mic_active, self.owes_mic_event = active, False
        self.supervisor.send({"event": "mic", "active": active})

    async def run_session(self) -> None:
        try:
            async with asyncio.timeout(BAR_START_S):
                await self.wait_for_bar()
                self.application.native_address.set_result(
                    (
                        f"ws://{HOST}:{self.port}/ws",
                        {"Authorization": f"Bearer {self.token}"},
                    )
                )
                await self.bar_shown.wait()
            self.announce()
            while True:
                await self.perform(await self.commands.get())
        except Exception as error:
            # Without this task a hold would no longer keep the user's dictation from SGLive.
            print(f"SGLive's bar failed: {error!r}", file=sys.stderr)
            self.should_exit = True

    async def wait_for_bar(self) -> None:
        """A bar that answers has made its panel and runs; it stays hidden until the session connects."""
        while self.gateway.bar_is_available():
            try:
                pointer_id = await self.gateway.bar.lock_pointer()
            except TimeoutError:
                await asyncio.sleep(BAR_RETRY_S)
            else:
                self.gateway.bar.unlock_pointer(pointer_id)
                return
        raise RuntimeError("the bar did not start")

    async def perform(self, command: Command | None) -> None:
        if command is None:
            pass
        elif command.hold is not None:
            await self.gateway.hold_microphone(command.hold)
        elif command.raw_mic is not None:
            self.gateway.raw_microphone = command.raw_mic
        elif command.started:
            self.gateway.show_started()
        else:
            self.wanted_mic = command.mic
        if self.wanted_mic is None or self.gateway.mic_pending:
            return
        wanted, self.wanted_mic = self.wanted_mic, None
        self.owes_mic_event = True
        if wanted != self.gateway.mic_active:
            await self.gateway.handle_bar_command("toggle_mic", "Voxt")
        else:
            pass
        # Nothing to do, or refused during a hold: no mic_state will say so.
        if self.owes_mic_event and not self.gateway.mic_pending:
            self.report_mic(self.gateway.mic_active)
        else:
            pass


def run() -> int:
    supervisor = Supervisor()
    try:
        start = read_start_line(supervisor.input)
    except ValueError as error:
        print(error, file=sys.stderr)
        return BAD_INPUT
    set_credentials(start.key, start.decision_key)
    config.request_shape = start.request
    config.decision_request_shape = start.decision_request
    if start.asr_base_url is not None:
        config.settings = config.settings.model_copy(
            update={"asr_base_url": start.asr_base_url.rstrip("/")}
        )
    else:
        pass
    # The other modules read the settings and the environment when they are imported.
    from gateway import server as application

    server = SupervisedServer(application, supervisor, start.token)
    server.run()
    return server.exit_code()
