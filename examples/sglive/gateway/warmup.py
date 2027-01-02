"""Warm the model servers when the gateway starts, so that the user's first request does not meet a cold one."""

from __future__ import annotations

import asyncio
import io
import sys
import time
from contextlib import suppress

import httpx
from gateway.executor.executor import Executor
from gateway.executor.options import STYLE, VIEWPORT
from gateway.executor.prefill import FramePrefill
from gateway.executor.requests import is_own_server
from gateway.executor.tabs import Tabs
from gateway.router import route_request
from gateway.session.listen_ahead import never, no_events
from gateway.tick import TickConfig
from PIL import Image

# Note (Jiaxin Deng): a hybrid model's cache keeps a state only where two prompts part, so the two of a pair part right after what every request shares: the router's at the session, the executor's at the screenshot.
REQUESTS = ("Nothing to do yet.", "Still nothing to do.")
TYPED = [
    line
    for request in REQUESTS
    for line in (f'User: "{request}"', f"  you: type_text {request}")
]
# Note (Yihao Quan): a running dictation has a prompt of its own, so it gets a pair of its own. A session keeps its newest lines and can begin with either kind.
SESSIONS = ([], TYPED[:1], TYPED[:2], TYPED[1:])
SECOND_OF_SILENCE = bytes(2 * 16000)
YIELD_CHECK_S = 0.05


class NoScreen(Tabs):
    """Stands in for the user's screen, which the warm-up can then neither read nor touch."""

    async def describe(self) -> str:
        return ""

    async def describe_for_executor(self, size: tuple[int, int]) -> str:
        return ""


async def is_warmable(server: Executor) -> bool:
    if server.claude or not is_own_server(server.base_url):
        return False
    else:
        prefill = FramePrefill(
            server.base_url, server.http, server.emit, server.key_variable
        )
    try:
        return not await prefill.busy()
    except httpx.TransportError:
        # Note (Jiaxin Deng): late is not busy: a round trip through an SSH tunnel or a first connection to localhost on Windows can take 0.25 s, and the limit is 0.2 s. A server that is down fails the request itself.
        return True


async def warm_models(gateway, vocabulary: str) -> str:
    from gateway.config import settings

    if settings.agent_backend == "async_llm":
        if (
            settings.async_llm_calibrate
            and (settings.async_llm_vision or settings.async_llm_pure_vision)
            and settings.async_llm_ws
        ):
            from gateway.async_llm_calibration import run_startup_calibration

            waited = 0.0
            while getattr(gateway, "tabs", None) is None and waited < 3.0:
                await asyncio.sleep(0.05)
                waited += 0.05
            cal = await run_startup_calibration(gateway)
            gateway.async_llm_calibration = cal
            return cal.summary_line()
        return "async_llm: skipped HTTP router/executor warm-up"
    router = gateway.make_executor(False, no_events, never)
    vision = gateway.make_executor(True, no_events, never)
    vision.tabs = NoScreen([])
    # Note (Jiaxin Deng): asked before the first request, which would count as load on a server that does both.
    if router.base_url == vision.base_url and bool(router.claude) == bool(
        vision.claude
    ):
        routes = looks = await is_warmable(router)
    else:
        routes, looks = await asyncio.gather(is_warmable(router), is_warmable(vision))
    await gateway.models_loading(("router",) * routes + ("executor",) * looks)
    router_report = executor_report = "skipped"
    # Note (Jiaxin Deng): a server that has replied is warm, even if its reply cannot be read as an action.
    if routes:
        router_report = "warm"
        try:
            for request, session in zip(REQUESTS * 2, SESSIONS):
                with suppress(ValueError):
                    await route_request(
                        gateway.http,
                        router.base_url,
                        router.model,
                        request,
                        session,
                        "",
                        vocabulary,
                        router.reasoning,
                    )
        except httpx.HTTPError as exc:
            router_report = f"failed with {exc!r}"
            await gateway.model_answered("router")
        else:
            await gateway.model_answered("router", is_warm=True)
    else:
        pass
    if looks:
        executor_report = "warm"
        try:
            for request, shade in zip(REQUESTS, ("black", "white")):
                shot = io.BytesIO()
                if STYLE == "tick":
                    Image.new("RGB", TickConfig().frame_box, shade).save(shot, "JPEG")
                    await vision.warm(request, shot.getvalue())
                else:
                    size = VIEWPORT["width"], VIEWPORT["height"]
                    Image.new("RGB", size, shade).save(shot, "JPEG")
                    vision.messages.clear()
                    with suppress(ValueError):
                        async for _ in vision.ask_model(
                            gateway.http, request, [], "", shot.getvalue()
                        ):
                            pass
        except httpx.HTTPError as exc:
            executor_report = f"failed with {exc!r}"
            await gateway.model_answered("executor")
        else:
            await gateway.model_answered("executor", is_warm=True)
    else:
        pass
    return f"router {router_report}, executor {executor_report}"


async def warm_speech(gateway, asr_url: str) -> str:
    if is_own_server(asr_url):
        await gateway.models_loading(("asr",))
        # Note (Jiaxin Deng): a sample of its own, so that a cold server does not count in the latency of the user's speech.
        gateway.samples["warm_up_asr_ms"] = []
        try:
            await gateway.transcribe(SECOND_OF_SILENCE, sample="warm_up_asr_ms")
        except Exception:
            # Not only an HTTP error: the reply may also be no JSON.
            await gateway.model_answered("asr")
            raise
        await gateway.model_answered("asr", is_warm=True)
        return "speech recognition warm"
    else:
        return "speech recognition skipped"


async def warm_up(gateway, asr_url: str, vocabulary: str) -> None:
    """Performs nothing, ends as soon as the user has a request, and prints one line."""
    started = time.perf_counter()
    warming = {
        "router and executor": asyncio.create_task(warm_models(gateway, vocabulary)),
        "speech recognition": asyncio.create_task(warm_speech(gateway, asr_url)),
    }
    try:
        while not all(task.done() for task in warming.values()) and not (
            # Note (Jiaxin Deng): listening ahead sends requests while the user is still talking.
            (gateway.listen_ahead and gateway.speech)
            or any(task and not task.done() for task in (gateway.pending, gateway.task))
        ):
            await asyncio.wait(warming.values(), timeout=YIELD_CHECK_S)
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
    print(f"Warm-up took {elapsed_ms:.0f} ms: {'; '.join(reports)}", file=sys.stderr)
