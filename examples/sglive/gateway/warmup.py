"""Warm the model servers when the gateway starts, so that the user's first request does not meet a cold one."""

from __future__ import annotations

import asyncio
import io
import ipaddress
import json
import sys
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from urllib.parse import urlsplit

import httpx
from gateway.executor import VIEWPORT, Executor, FramePrefill, Tabs
from gateway.listen_ahead import never, no_events
from gateway.router import route_request
from PIL import Image

# Note (Jiaxin Deng): a hybrid model's cache keeps a state only where two prompts part, so the two of a pair part right after what every request shares: the router's at the session, the executor's at the screenshot.
REQUESTS = ("Nothing to do yet.", "Still nothing to do.")
SECOND_OF_SILENCE = bytes(2 * 16000)
YIELD_CHECK_S = 0.05
MODEL_ORDER = ("router", "executor", "asr")


class NoScreen(Tabs):
    """Stands in for the user's screen, which the warm-up can then neither read nor touch."""

    async def describe(self) -> str:
        return ""


class WarmupReply:
    """Checks that a streaming warm-up reply carries a model choice and no error payload."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.has_choice = False
        self.has_error = False

    def __getattr__(self, name: str):
        return getattr(self.response, name)

    def raise_for_status(self) -> WarmupReply:
        self.response.raise_for_status()
        return self

    async def aiter_lines(self):
        async for raw in self.response.aiter_lines():
            line = raw.strip()
            if line.startswith("event:"):
                if line.removeprefix("event:").strip() == "error":
                    self.has_error = True
            elif line.startswith("data:"):
                payload = line.removeprefix("data:").strip()
                if payload and payload != "[DONE]":
                    try:
                        data = json.loads(payload)
                    except ValueError:
                        self.has_error = True
                    else:
                        choices = (
                            data.get("choices") if isinstance(data, dict) else None
                        )
                        if not isinstance(data, dict) or data.get("error") is not None:
                            self.has_error = True
                        elif isinstance(choices, list):
                            for choice in choices:
                                if not isinstance(choice, dict):
                                    continue
                                if choice.get("finish_reason") in ("error", "abort"):
                                    self.has_error = True
                                elif isinstance(choice.get("delta"), dict):
                                    self.has_choice = True
            yield raw


class WarmupHttp:
    """Wraps gateway.http during warm-up to verify each model returned a valid choice."""

    def __init__(self, http: httpx.AsyncClient) -> None:
        self.http = http
        self.answered = False

    async def post(self, *args, **kwargs) -> httpx.Response:
        self.answered = False
        response = await self.http.post(*args, **kwargs)
        if response.is_success:
            try:
                data = response.json()
            except ValueError:
                data = None
            choices = data.get("choices") if isinstance(data, dict) else None
            self.answered = (
                isinstance(data, dict)
                and data.get("error") is None
                and isinstance(choices, list)
                and bool(choices)
                and isinstance(choices[0], dict)
                and choices[0].get("finish_reason") not in ("error", "abort")
                and isinstance(choices[0].get("message"), dict)
            )
        return response

    @asynccontextmanager
    async def stream(self, *args, **kwargs):
        self.answered = False
        async with self.http.stream(*args, **kwargs) as response:
            reply = WarmupReply(response)
            try:
                yield reply
            finally:
                self.answered = (
                    response.is_success and reply.has_choice and not reply.has_error
                )


def is_own_server(url: str) -> bool:
    """Whether the address is a loopback or private one; anything else may be a hosted endpoint that charges for each request."""
    host = urlsplit(url).hostname
    try:
        return host == "localhost" or not ipaddress.ip_address(host).is_global
    except ValueError:
        return False


async def is_warmable(server: Executor) -> bool:
    if server.claude or not is_own_server(server.base_url):
        return False
    else:
        prefill = FramePrefill(server.base_url, server.http, server.key_variable)
    try:
        return not await prefill.busy()
    except httpx.TransportError:
        # Note (Jiaxin Deng): late is not busy: a round trip through an SSH tunnel or a first connection to localhost on Windows can take 0.25 s, and the limit is 0.2 s. A server that is down fails the request itself.
        return True


async def warm_models(
    gateway, vocabulary: str, on_ready: Callable[[str], None] | None = None
) -> str:
    router = gateway.make_executor(False, no_events, never)
    vision = gateway.make_executor(True, no_events, never)
    vision.tabs = NoScreen([])
    # Note (Jiaxin Deng): asked before the first request, which would count as load on a server that does both.
    routes, looks = await is_warmable(router), await is_warmable(vision)
    router_report = executor_report = "skipped"
    # Note (Jiaxin Deng): a server that has replied is warm, even if its reply cannot be read as an action.
    if routes:
        router_report = "warm"
        probe = WarmupHttp(gateway.http)
        router_ok = True
        try:
            for request, session in zip(REQUESTS, ([], [f'User: "{REQUESTS[0]}"'])):
                probe.answered = False
                with suppress(ValueError):
                    await route_request(
                        probe,
                        router.base_url,
                        router.model,
                        request,
                        session,
                        "",
                        vocabulary,
                        router.reasoning,
                    )
                if not probe.answered:
                    router_ok = False
                    router_report = "failed with invalid reply"
                    break
        except httpx.HTTPError as exc:
            router_ok = False
            router_report = f"failed with {exc!r}"
        if router_ok and on_ready is not None:
            on_ready("router")
    else:
        pass
    if looks:
        executor_report = "warm"
        probe = WarmupHttp(gateway.http)
        executor_ok = True
        try:
            for request, shade in zip(REQUESTS, ("black", "white")):
                shot = io.BytesIO()
                size = VIEWPORT["width"], VIEWPORT["height"]
                Image.new("RGB", size, shade).save(shot, "JPEG")
                vision.messages.clear()
                probe.answered = False
                with suppress(ValueError):
                    async for _ in vision.ask_model(
                        probe, request, [], "", shot.getvalue()
                    ):
                        pass
                if not probe.answered:
                    executor_ok = False
                    executor_report = "failed with invalid reply"
                    break
        except httpx.HTTPError as exc:
            executor_ok = False
            executor_report = f"failed with {exc!r}"
        if executor_ok and on_ready is not None:
            on_ready("executor")
    else:
        pass
    return f"router {router_report}, executor {executor_report}"


async def warm_speech(
    gateway, asr_url: str, on_ready: Callable[[str], None] | None = None
) -> str:
    if is_own_server(asr_url):
        # Note (Jiaxin Deng): a sample of its own, so that a cold server does not count in the latency of the user's speech.
        gateway.samples["warm_up_asr_ms"] = []
        await gateway.transcribe(SECOND_OF_SILENCE, sample="warm_up_asr_ms")
        if on_ready is not None:
            on_ready("asr")
        return "speech recognition warm"
    else:
        return "speech recognition skipped"


async def warm_up(
    gateway, asr_url: str, vocabulary: str, *, run_token: object | None = None
) -> None:
    """Performs nothing, ends as soon as the user has a request, and prints one line."""
    started = time.perf_counter()
    if run_token is None:
        run_token = gateway.warmup_run
    if gateway.warmup_run is not run_token:
        return
    ready: set[str] = set()
    changed = asyncio.Event()
    announced: tuple[str, ...] = ()
    finished = False

    def mark_ready(name: str) -> None:
        if gateway.warmup_run is not run_token:
            return
        ready.add(name)
        gateway.ready_models = tuple(model for model in MODEL_ORDER if model in ready)
        changed.set()

    async def announce_ready() -> None:
        nonlocal announced
        while True:
            changed.clear()
            if gateway.warmup_run is not run_token:
                return
            current = tuple(model for model in MODEL_ORDER if model in ready)
            if current and current != announced:
                announced = current
                try:
                    await gateway.broadcast(
                        {"type": "models_ready", "models": list(current)}
                    )
                except OSError:
                    pass
                continue
            if finished:
                return
            await changed.wait()

    warming = {
        "router and executor": asyncio.create_task(
            warm_models(gateway, vocabulary, mark_ready)
        ),
        "speech recognition": asyncio.create_task(
            warm_speech(gateway, asr_url, mark_ready)
        ),
    }
    announcer = asyncio.create_task(announce_ready())
    try:
        try:
            while (
                pending := [task for task in warming.values() if not task.done()]
            ) and not (
                # Note (Jiaxin Deng): listening ahead sends requests while the user is still talking.
                (gateway.listen_ahead and gateway.speech)
                or any(
                    task and not task.done() for task in (gateway.pending, gateway.task)
                )
            ):
                await asyncio.wait(pending, timeout=YIELD_CHECK_S)
        finally:
            for task in warming.values():
                task.cancel()
            await asyncio.gather(*warming.values(), return_exceptions=True)
        reports = []
        for name, task in warming.items():
            if task.cancelled():
                reports.append(f"{name} stopped for the user")
            elif task.exception():
                reports.append(f"{name} failed with {task.exception()!r}")
            else:
                reports.append(task.result())
        elapsed_ms = (time.perf_counter() - started) * 1000
        finished = True
        changed.set()
        await announcer
    except BaseException:
        announcer.cancel()
        await asyncio.gather(announcer, return_exceptions=True)
        raise
    print(f"Warm-up took {elapsed_ms:.0f} ms: {'; '.join(reports)}", file=sys.stderr)
