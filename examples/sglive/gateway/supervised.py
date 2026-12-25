"""The gateway as a child of another program, behind --supervised: secrets in and life by standard input."""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
from io import FileIO

import uvicorn
from fastapi import FastAPI
from gateway import config
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.datastructures import Headers
from starlette.types import Receive, Scope, Send

HOST = "127.0.0.1"
STDIN = 0
MAX_LINE_BYTES = 65536
# No spaces or line breaks: an HTTP library names a header it refuses, with the key in it, in its error.
SECRET = r"^[\x21-\x7e]*$"
# Voxt waits 5 s before it sends SIGTERM, so both limits together stay below that.
CONNECTIONS_CLOSE_S = 2
EXIT_LIMIT_S = 4.5
BAD_INPUT = 2
FORCED_EXIT = 4


class StartLine(BaseModel):
    """The one line of JSON that the supervisor writes to standard input."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: str = Field(min_length=32, pattern=SECRET)
    key: str = Field("", pattern=SECRET)
    request: config.RequestShape | None = None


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


class SupervisedServer(uvicorn.Server):
    async def startup(self, sockets: None = None) -> None:
        await super().startup(sockets)
        # After a failed start uvicorn exits with code 3 and does not come here.
        port = self.servers[0].sockets[0].getsockname()[1]
        print(json.dumps({"event": "ready", "port": port}), flush=True)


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


def set_credentials(key: str) -> None:
    """Puts the key where the model clients look for it, in place of any the supervisor had in its environment."""
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_") or name.endswith("_API_KEY"):
            os.environ.pop(name)
        else:
            pass
    settings = config.settings
    os.environ["EXECUTOR_API_KEY"] = key
    if settings.vision_model.startswith("claude-"):
        os.environ["ANTHROPIC_API_KEY"] = key
        os.environ["ANTHROPIC_BASE_URL"] = settings.vision_base_url.removesuffix("/v1")
    else:
        pass


def exit_with_input(standard_input: FileIO, server: SupervisedServer) -> None:
    """Runs in a thread, so that a stuck event loop cannot keep the process alive."""
    while standard_input.read(MAX_LINE_BYTES):
        pass
    # A supervisor that crashed reads no more output, and a failed print must not cut the cleanup short.
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, sys.stdout.fileno())
    os.dup2(null, sys.stderr.fileno())
    # The server closes the connection, which stops the task, which lets go of a held key or button.
    server.should_exit = True
    time.sleep(EXIT_LIMIT_S)
    os._exit(FORCED_EXIT)


def run() -> int:
    # Unbuffered: a thread that waits in a buffered read holds a lock that Python needs to exit.
    standard_input = FileIO(STDIN, closefd=False)
    try:
        start = read_start_line(standard_input)
    except ValueError as error:
        print(error, file=sys.stderr)
        return BAD_INPUT
    set_credentials(start.key)
    config.request_shape = start.request
    # The other modules read the settings and the environment when they are imported.
    from gateway.server import app

    server = SupervisedServer(
        uvicorn.Config(
            TokenGate(app, start.token),
            host=HOST,
            port=0,
            # Standard output has only the ready line.
            access_log=False,
            timeout_graceful_shutdown=CONNECTIONS_CLOSE_S,
        )
    )
    threading.Thread(
        target=exit_with_input, args=(standard_input, server), daemon=True
    ).start()
    server.run()
    return 0
