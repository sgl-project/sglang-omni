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
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

import httpx
from gateway import config
from gateway.executor.prompts import SYSTEM_PROMPT
from gateway.model_profiles import model_profile
from pydantic import JsonValue

# Voxt looks for these words on standard error (Voxt/internal/sglive/process.go).
LOG_PREFIX = "SGLive could not do a request: "
# Note (JinyanSu1): literal JSON text must fit through its closing quote before any text can be entered.
LINE_MAX_TOKENS = 4096
REASONING_TOKENS = 2000
# What a retry of a cut-off reply may ask for; some hosted models refuse more.
MOST_TOKENS = 8192
THINKING_OFF = {"type": "disabled"}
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


@dataclass
class ModelTiming:
    started: float
    record_stages: bool
    first_text_ms: float | None = None
    usage: dict | None = None
    # Set when --ask-again-seconds sent the request a second time: whether the step read that reply.
    second_request: Literal["unused", "used"] | None = None
    # Added to the record only with SGLIVE_STEP_TIMING=1.
    stages: dict[str, float] = field(default_factory=dict)

    def reached(self, stage: str) -> None:
        """Notes when a stage of the reply was first reached."""
        if self.record_stages and stage not in self.stages:
            self.stages[stage] = (time.monotonic() - self.started) * 1000
        else:
            pass

    def text_received(self) -> None:
        if self.first_text_ms is None:
            self.first_text_ms = (time.monotonic() - self.started) * 1000


MODEL_TIMING: ContextVar[ModelTiming | None] = ContextVar("MODEL_TIMING", default=None)


def start_turn(emit: Callable[[dict], Awaitable[None]], request_id: str | None) -> None:
    """Names the model calls that follow in this task, and in the tasks it starts, after one turn: the client's
    request when it sent an id, so its client can find them."""
    TURN.set(Turn(request_id or f"turn-{uuid.uuid4().hex[:12]}", emit))


@asynccontextmanager
async def model_call(kind: str) -> AsyncIterator[str]:
    """Gives one request to a model server its id, then records the request with its send and end times and how it ended.

    The times are wall-clock nanoseconds, the clock of the sglang-omni request profiler, so the server's own
    records of the request can be found by its id and lined up with the gateway's.
    """
    turn = TURN.get()
    # SGLang refuses a rid in use, and another gateway may send the same client id to one server.
    call_id = f"{turn.id if turn else 'gateway'}-{kind}-{uuid.uuid4().hex[:12]}"
    sent_ns = time.time_ns()
    # A cancelled call, as for speech that went on or a step whose stream was left, ends before the server's answer.
    outcome = "returned"
    timing = ModelTiming(
        time.monotonic(), record_stages=os.environ.get("SGLIVE_STEP_TIMING") == "1"
    )
    token = MODEL_TIMING.set(timing)
    try:
        yield call_id
    except (asyncio.CancelledError, GeneratorExit):
        outcome = "cancelled"
        raise
    except BaseException:
        outcome = "raised"
        raise
    finally:
        MODEL_TIMING.reset(token)
        if turn is not None:
            await turn.emit(
                {
                    "type": "model_call",
                    "turn": turn.id,
                    "id": call_id,
                    "kind": kind,
                    "sent_ns": sent_ns,
                    "ended_ns": time.time_ns(),
                    "outcome": outcome,
                    "sent_monotonic_ns": int(timing.started * 1e9),
                    "ended_monotonic_ns": time.monotonic_ns(),
                    "elapsed_ms": (time.monotonic() - timing.started) * 1000,
                    "first_text_ms": timing.first_text_ms,
                    "usage": timing.usage,
                    **(
                        {"second_request": timing.second_request}
                        if timing.second_request is not None
                        else {}
                    ),
                    **timing.stages,
                }
            )
        else:
            pass


@dataclass(frozen=True)
class RequestOptions:
    """Credentials and request shape for a separately configured service."""

    key_variable: str
    request_shape: config.RequestShape | None


def request_options_kwargs(options: RequestOptions | None) -> dict[str, RequestOptions]:
    return {"request_options": options} if options is not None else {}


def request_shape(options: RequestOptions | None) -> config.RequestShape | None:
    return config.request_shape if options is None else options.request_shape


def with_call_id(
    body: dict, call_id: str, base_url: str, options: RequestOptions | None = None
) -> dict:
    """SGLang names its own records of a request after its rid; hosted APIs reject the field."""
    # Note (Jiaxin Deng): Voxt gives a custom service no request shape, also when it is a hosted one.
    if (
        request_shape(options) is None
        and model_profile(body["model"]).sglang_extensions
        and is_own_server(base_url)
    ):
        return {**body, "rid": call_id}
    else:
        return body


def executor_headers(key_variable: str = "EXECUTOR_API_KEY") -> dict[str, str]:
    """Attach credentials per request because the router also uses its client for ASR."""
    key = os.environ.get(key_variable, "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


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


def with_reasoning(
    body: dict,
    reasoning: str | None,
    base_url: str,
    options: RequestOptions | None = None,
) -> dict:
    """Replace the thinking switch with an effort level; any thinking shares max_tokens, so that grows."""
    shape = request_shape(options)
    profile = model_profile(body["model"])
    extra_body = dict(shape.extra_body) if shape else {}
    if not profile.thinking_switch and extra_body.get("thinking") == THINKING_OFF:
        # Voxt turns thinking off for all of Moonshot's models.
        del extra_body["thinking"]
        reasoning = reasoning or "low"
    else:
        pass
    if reasoning:
        body.pop("chat_template_kwargs", None)
        body["reasoning_effort"] = reasoning
        if reasoning != "none":
            body["max_tokens"] += REASONING_TOKENS
            if profile.thinking_budget:
                del body["reasoning_effort"]
                body["chat_template_kwargs"] = {
                    "enable_thinking": True,
                    "thinking_budget": profile.thinking_budget,
                }
    elif not profile.thinking_switch:
        body["max_tokens"] += REASONING_TOKENS
    # A custom service has no request shape, even when a hosted API rejects SGLang's fields.
    if shape or not profile.sglang_extensions or not is_own_server(base_url):
        if not reasoning:
            body.pop("chat_template_kwargs", None)
        body.pop("priority", None)
        if isinstance(body.get("stream_options"), dict):
            body["stream_options"].pop("continuous_usage_stats", None)
    if not profile.custom_temperature:
        body.pop("temperature", None)
    if shape:
        body[shape.max_tokens_field] = body.pop("max_tokens")
        return merge_patch(body, extra_body)
    elif not profile.sglang_extensions and "max_tokens" in body:
        body["max_completion_tokens"] = body.pop("max_tokens")
    return body


def least_reasoning(model: str, options: RequestOptions | None = None) -> str | None:
    """The effort for a one-word answer of a model that cannot stop thinking, unless the user set how it thinks."""
    shape = request_shape(options)
    chosen = shape.extra_body if shape else {}
    is_set = {"thinking", "reasoning", "reasoning_effort"} & chosen.keys()
    return None if model_profile(model).thinking_switch or is_set else "low"


def with_more_room(body: dict) -> dict:
    """The request again after its reply was all thinking or cut off: a higher limit and less thinking."""
    roomy = dict(body)
    for name in ("max_tokens", "max_completion_tokens"):
        if name in roomy:
            roomy[name] = max(roomy[name], min(2 * roomy[name], MOST_TOKENS))
    effort = roomy.get("reasoning_effort")
    if effort not in (None, "none", "minimal") or (
        effort is None
        and not model_profile(roomy["model"]).thinking_switch
        # A service may refuse an effort next to its own field for thinking.
        and not {"thinking", "reasoning"} & roomy.keys()
    ):
        roomy["reasoning_effort"] = "low"
    return roomy


LineImages = str | tuple[str, str, str]


def look_message(images: Sequence[str], text: str) -> dict:
    """What one step shows the model: the screen, then the words about it."""
    return {
        "role": "user",
        "content": [
            *[{"type": "image_url", "image_url": {"url": url}} for url in images],
            {"type": "text", "text": text},
        ],
    }


def line_body(
    model: str,
    image: LineImages,
    text: str,
    system: str = SYSTEM_PROMPT,
    max_tokens: int = LINE_MAX_TOKENS,
    earlier: Sequence[dict] = (),
) -> dict:
    """The request of one line-style step. earlier: the messages of the steps before it."""
    images = [image] if isinstance(image, str) else image
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            *earlier,
            look_message(images, text),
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
# Note (shichangs): allow a short round trip for HTTP trailers without another full model timeout after the final marker.
STREAM_CLOSE_TIMEOUT_S = 0.2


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
    encoding = "utf-8-sig"
    clock = asyncio.get_running_loop().time
    heard = [clock()]
    chunks = chunks_in_time(reply, heard)
    timing = MODEL_TIMING.get()
    if timing is not None:
        timing.reached("response_ms")
    async for chunk in chunks:
        if timing is not None:
            timing.reached("first_chunk_ms")
        # Bytes split only at CR, LF and CRLF. A UTF-8 character can span chunks.
        for part in chunk.splitlines(keepends=True):
            pending.extend(part)
            if part.endswith((b"\r", b"\n")):
                text = pending.rstrip(b"\r\n").decode(encoding, errors="replace")
                encoding = "utf-8"
                pending.clear()
                if text:
                    yield text
                    payload = sse_payload(text)
                    if payload == "[DONE]":
                        # Note (shichangs): tool calls stop at the marker. Line readers continue for connection reuse.
                        with suppress(httpx.HTTPError, TimeoutError):
                            async with asyncio.timeout(STREAM_CLOSE_TIMEOUT_S):
                                async for trailing in chunks:
                                    if trailing.strip():
                                        break
                                    else:
                                        pass
                        return
                    # After the yield: the time in which an action was performed is not the model's.
                    elif payload:
                        heard[0] = clock()
                    else:
                        pass
                else:
                    pass
            else:
                pass
    tail = pending.decode(encoding, errors="replace")
    if tail:
        yield tail
    else:
        pass


def sse_payload(line: str) -> str:
    return line[5:].strip() if line.startswith("data:") else ""
