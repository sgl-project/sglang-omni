"""The parts of a Chat Completions request."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import itertools
import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from gateway import config
from gateway.executor.prompts import SYSTEM_PROMPT
from pydantic import JsonValue

# Note (JinyanSu1): literal JSON text must fit through its closing quote before any text can be entered.
LINE_MAX_TOKENS = 4096
REASONING_TOKENS = 2000
UPLOAD_IDS = itertools.count(1)
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
# Note (Jiaxin Deng): the mounts of every HTTP client. Python also reads the proxy from the settings of macOS, but not that
# loopback goes around it, so the proxy got the speech and the screen meant for a server on this machine.
DIRECT_LOOPBACK: dict[str, None] = {
    f"all://[{host}]" if ":" in host else f"all://{host}": None
    for host in LOOPBACK_HOSTS
}


@asynccontextmanager
async def screen_upload(emit: Callable[[dict], Awaitable[None]]) -> AsyncIterator[None]:
    """Tells the clients that a request with the user's screen in it is out, until it ends."""
    event = {"type": "screen_upload", "id": next(UPLOAD_IDS)}
    try:
        await emit({**event, "state": "start"})
        yield
    finally:
        await emit({**event, "state": "end"})


@dataclass(frozen=True)
class Turn:
    """One utterance or typed request, and where the records of the model calls made for it go."""

    id: str
    emit: Callable[[dict], Awaitable[None]]


TURN: ContextVar[Turn | None] = ContextVar("TURN", default=None)


def start_turn(emit: Callable[[dict], Awaitable[None]], request_id: str | None) -> None:
    """Names the model calls that follow in this task, and in the tasks it starts, after one turn: the client's
    request when it sent an id, so its client can find them."""
    TURN.set(Turn(request_id or f"turn-{uuid.uuid4().hex[:12]}", emit))


@asynccontextmanager
async def model_call(kind: str) -> AsyncIterator[str]:
    """Gives one request to a model server its id, then records the request with its send and end times.

    The times are wall-clock nanoseconds, the clock of the sglang-omni request profiler, so the server's own
    records of the request can be found by its id and lined up with the gateway's.
    """
    turn = TURN.get()
    # SGLang refuses a rid in use, and another gateway may send the same client id to one server.
    call_id = f"{turn.id if turn else 'gateway'}-{kind}-{uuid.uuid4().hex[:12]}"
    sent_ns = time.time_ns()
    try:
        yield call_id
    finally:
        if turn is not None:
            await turn.emit(
                {
                    "type": "model_call",
                    "turn": turn.id,
                    "id": call_id,
                    "kind": kind,
                    "sent_ns": sent_ns,
                    "ended_ns": time.time_ns(),
                }
            )
        else:
            pass


def with_call_id(body: dict, call_id: str) -> dict:
    """SGLang names its own records of a request after its rid; hosted APIs reject the field, as with_reasoning knows."""
    if config.request_shape is None and uses_sglang_extensions(body["model"]):
        return {**body, "rid": call_id}
    else:
        return body


def executor_headers(key_variable: str = "EXECUTOR_API_KEY") -> dict[str, str]:
    """Attach credentials per request because the router also uses its client for ASR."""
    key = os.environ.get(key_variable, "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def uses_sglang_extensions(model: str) -> bool:
    """Whether this model's server is sglang/vLLM-style and accepts its Chat Completions extensions, as
    opposed to OpenAI's hosted API, which rejects unrecognized fields outright. gpt-oss is an open-weight
    model commonly self-served by sglang, not OpenAI's own naming for a hosted one."""
    name = model.strip().lower().rsplit("/", 1)[-1]
    return not name.startswith("gpt-") or name.startswith("gpt-oss")


def merge_patch(document: dict, patch: dict[str, JsonValue]) -> dict:
    """RFC 7386, as Voxt applies the request settings of a service."""
    merged = dict(document)
    for name, value in patch.items():
        if value is None:
            merged.pop(name, None)
        elif isinstance(value, dict):
            inner = merged.get(name)
            merged[name] = merge_patch(inner if isinstance(inner, dict) else {}, value)
        else:
            merged[name] = value
    return merged


def rejects_custom_temperature(model: str) -> bool:
    """Whether OpenAI's hosted API for this model only accepts the default temperature (1), rejecting any
    other value outright. True of the gpt-6 family; gpt-4o and gpt-5 still accept temperature 0.
    """
    name = model.strip().lower().rsplit("/", 1)[-1]
    return name.startswith("gpt-6")


def with_reasoning(body: dict, reasoning: str | None) -> dict:
    """Replace the thinking switch with an effort level; any thinking shares max_tokens, so that grows."""
    if reasoning:
        body.pop("chat_template_kwargs", None)
        body["reasoning_effort"] = reasoning
        if reasoning != "none":
            body["max_tokens"] += REASONING_TOKENS
    shape = config.request_shape
    if shape or not uses_sglang_extensions(body["model"]):
        if not reasoning:
            body.pop("chat_template_kwargs", None)
        body.pop("priority", None)
        if isinstance(body.get("stream_options"), dict):
            body["stream_options"].pop("continuous_usage_stats", None)
    if rejects_custom_temperature(body["model"]):
        body.pop("temperature", None)
    if shape:
        body[shape.max_tokens_field] = body.pop("max_tokens")
        return merge_patch(body, shape.extra_body)
    elif not uses_sglang_extensions(body["model"]) and "max_tokens" in body:
        body["max_completion_tokens"] = body.pop("max_tokens")
    return body


LineImages = str | tuple[str, str, str]


def line_body(
    model: str,
    image: LineImages,
    text: str,
    system: str = SYSTEM_PROMPT,
    max_tokens: int = LINE_MAX_TOKENS,
) -> dict:
    """The request of one line-style step."""
    images = [image] if isinstance(image, str) else image
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    *[
                        {"type": "image_url", "image_url": {"url": url}}
                        for url in images
                    ],
                    {"type": "text", "text": text},
                ],
            },
        ],
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }


def data_url(shot: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(shot).decode()


def request_key(body: dict) -> bytes:
    return hashlib.sha1(json.dumps(body["messages"]).encode()).digest()


def is_own_server(url: str) -> bool:
    """Whether the address is a loopback or private one; anything else may be a hosted endpoint that charges for each request."""
    host = urlsplit(url).hostname
    try:
        return host == "localhost" or not ipaddress.ip_address(host).is_global
    except ValueError:
        return False


# Note (Jiaxin Deng): httpx counts any byte as an answer, so a server that sent only keep-alives held a step forever.
SILENT_LIMIT_S = 60


async def chunks_in_time(
    reply: httpx.Response, heard: list[float]
) -> AsyncIterator[bytes]:
    """The bytes of a reply; heard[0] is when its last data was read."""
    chunks = reply.aiter_bytes()
    while True:
        try:
            async with asyncio.timeout_at(heard[0] + SILENT_LIMIT_S):
                chunk = await anext(chunks, None)
        except TimeoutError as exc:
            raise httpx.ReadTimeout(
                f"The model sent no data for {SILENT_LIMIT_S} s"
            ) from exc
        if chunk is None:
            return
        else:
            yield chunk


async def sse_lines(reply: httpx.Response) -> AsyncIterator[str]:
    """Read nonempty SSE lines. HTTPX also splits text at Unicode separators inside JSON."""
    pending = bytearray()
    clock = asyncio.get_running_loop().time
    heard = [clock()]
    async for chunk in chunks_in_time(reply, heard):
        # Bytes split only at CR, LF and CRLF. A UTF-8 character can span chunks.
        for part in chunk.splitlines(keepends=True):
            pending.extend(part)
            if part.endswith((b"\r", b"\n")):
                line = pending.rstrip(b"\r\n")
                pending.clear()
                if line:
                    text = line.decode(errors="replace")
                    yield text
                    # After the yield: the time in which an action was performed is not the model's.
                    if sse_payload(text):
                        heard[0] = clock()
                    else:
                        pass
                else:
                    pass
            else:
                pass
    if pending:
        yield pending.decode(errors="replace")
    else:
        pass


def sse_payload(line: str) -> str:
    return line[5:].strip() if line.startswith("data:") else ""
