# SPDX-License-Identifier: Apache-2.0
"""Give a loopback TTS service bounded priority over a dedicated SGLang LLM."""

import argparse
import asyncio
import ipaddress
import logging
import math
import os
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

logger = logging.getLogger(__name__)

SPEECH_BURST_SECONDS = 1.25
LLM_WINDOW_SECONDS = 0.25
CONTROL_TIMEOUT_SECONDS = 2.0
RESUME_ATTEMPTS = 3
HOP_HEADERS = frozenset(
    {
        b"connection",
        b"content-length",
        b"keep-alive",
        b"proxy-authenticate",
        b"proxy-authorization",
        b"proxy-connection",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
    }
)


def loopback_origin(value: str) -> httpx.URL:
    url = httpx.URL(value)
    address = ipaddress.ip_address(url.host)
    if (
        url.scheme != "http"
        or url.userinfo
        or url.path != "/"
        or url.query
        or url.fragment
        or not address.is_loopback
    ):
        raise ValueError("expected a plain HTTP origin with a numeric loopback address")
    elif url.port is not None and not 1 <= url.port <= 65535:
        raise ValueError("upstream port must be between 1 and 65535")
    else:
        return httpx.URL(scheme=url.scheme, host=str(address), port=url.port)


class SpeechPriority:
    def __init__(
        self, llm: httpx.AsyncClient, burst_s: float, llm_window_s: float
    ) -> None:
        self.llm = llm
        self.burst_s = burst_s
        self.llm_window_s = llm_window_s
        self.active = 0
        self.stopping = False
        self.changed = asyncio.Event()
        self.may_be_paused = False
        self.speech_epoch = 0
        self.priority_epoch = -1

    @contextmanager
    def speech(self) -> Iterator[None]:
        if self.active == 0:
            self.speech_epoch += 1
        else:
            pass
        self.active += 1
        self.changed.set()
        try:
            yield
        finally:
            self.active -= 1
            self.changed.set()

    def stop(self) -> None:
        self.stopping = True
        self.changed.set()

    async def control(self, path: str, payload: dict[str, str | bool]) -> bool:
        try:
            async with asyncio.timeout(CONTROL_TIMEOUT_SECONDS):
                response = await self.llm.post(path, json=payload)
                if path == "/pause_generation" and response.status_code in (401, 403):
                    # Authentication was rejected before the scheduler could pause.
                    self.may_be_paused = False
                else:
                    pass
                response.raise_for_status()
        except (httpx.HTTPError, TimeoutError) as error:
            logger.warning("LLM control %s failed: %s", path, error)
            return False
        else:
            return True

    async def resume(self) -> bool:
        resumed = await self.control(
            "/continue_generation", {"torch_empty_cache": False}
        )
        self.may_be_paused = not resumed
        return resumed

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while not self.stopping:
                if not self.active:
                    self.changed.clear()
                    await self.changed.wait()
                    continue
                else:
                    pass
                if self.priority_epoch == self.speech_epoch:
                    self.changed.clear()
                    await self.changed.wait()
                    continue
                else:
                    pass
                self.priority_epoch = self.speech_epoch
                self.may_be_paused = True
                if await self.control("/pause_generation", {"mode": "in_place"}):
                    deadline = loop.time() + self.burst_s
                    try:
                        async with asyncio.timeout_at(deadline):
                            while (
                                self.active
                                and self.priority_epoch == self.speech_epoch
                                and not self.stopping
                            ):
                                self.changed.clear()
                                await self.changed.wait()
                    except TimeoutError:
                        pass
                else:
                    pass
                while self.may_be_paused and not self.stopping:
                    if not await self.resume():
                        await asyncio.sleep(self.llm_window_s)
                    else:
                        pass
                if not self.stopping:
                    await asyncio.sleep(self.llm_window_s)
                else:
                    pass
        finally:
            for attempt in range(RESUME_ATTEMPTS):
                if not self.may_be_paused or await self.resume():
                    break
                elif attempt + 1 < RESUME_ATTEMPTS:
                    await asyncio.sleep(self.llm_window_s)
                else:
                    logger.error("LLM resume failed during shutdown")


def forward_headers(
    headers: Sequence[tuple[bytes, bytes]],
) -> list[tuple[bytes, bytes]]:
    connection_headers = {
        name.strip().lower()
        for header, value in headers
        if header.lower() == b"connection"
        for name in value.split(b",")
    }
    return [
        (name.lower(), value)
        for name, value in headers
        if name.lower() not in HOP_HEADERS | connection_headers | {b"host"}
    ]


async def wait_disconnect(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


class SpeechUpstream:
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        body = await request.body()
        tts: httpx.AsyncClient = request.state.tts
        priority: SpeechPriority = request.state.priority
        url = tts.base_url.copy_with(
            path=request.url.path, query=scope["query_string"] or None
        )
        is_speech = request.method == "POST"

        async def stream() -> None:
            sent_headers = False
            try:
                async with tts.stream(
                    request.method,
                    url,
                    headers=forward_headers(request.headers.raw),
                    content=body,
                ) as response:
                    await send(
                        {
                            "type": "http.response.start",
                            "status": response.status_code,
                            "headers": forward_headers(response.headers.raw),
                        }
                    )
                    sent_headers = True
                    async for chunk in response.aiter_raw():
                        await send(
                            {
                                "type": "http.response.body",
                                "body": chunk,
                                "more_body": True,
                            }
                        )
                    await send({"type": "http.response.body", "body": b""})
            except httpx.HTTPError as error:
                logger.warning("TTS upstream request failed: %s", error)
                if sent_headers:
                    raise
                else:
                    await PlainTextResponse("TTS upstream unavailable", 502)(
                        scope, receive, send
                    )

        async def serve() -> None:
            if is_speech:
                with priority.speech():
                    await stream()
            else:
                await stream()

        streaming = asyncio.create_task(serve())
        disconnect = asyncio.create_task(wait_disconnect(receive))
        try:
            done, _ = await asyncio.wait(
                (streaming, disconnect), return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                await task
        finally:
            for task in (streaming, disconnect):
                if not task.done():
                    task.cancel()
                else:
                    pass
            await asyncio.gather(streaming, disconnect, return_exceptions=True)


def create_app(
    tts_url: str,
    llm_url: str,
    *,
    burst_s: float = SPEECH_BURST_SECONDS,
    llm_window_s: float = LLM_WINDOW_SECONDS,
    tts_transport: httpx.AsyncBaseTransport | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
) -> Starlette:
    speech_origin = loopback_origin(tts_url)
    llm_origin = loopback_origin(llm_url)
    if speech_origin == llm_origin:
        raise ValueError("TTS and LLM must be separate services")
    elif not all(
        math.isfinite(value) and value > 0 for value in (burst_s, llm_window_s)
    ):
        raise ValueError("control intervals must be finite and positive")
    else:
        pass

    @asynccontextmanager
    async def lifespan(
        _application: Starlette,
    ) -> AsyncIterator[dict[str, httpx.AsyncClient | SpeechPriority]]:
        key = os.environ.get("SGLANG_ADMIN_API_KEY")
        async with (
            httpx.AsyncClient(
                base_url=speech_origin,
                timeout=120,
                trust_env=False,
                transport=tts_transport,
            ) as tts,
            httpx.AsyncClient(
                base_url=llm_origin,
                headers={"Authorization": f"Bearer {key}"} if key else {},
                timeout=CONTROL_TIMEOUT_SECONDS,
                trust_env=False,
                transport=llm_transport,
            ) as llm,
        ):
            priority = SpeechPriority(llm, burst_s, llm_window_s)
            controller = asyncio.create_task(priority.run())
            try:
                yield {"tts": tts, "priority": priority}
            finally:
                priority.stop()
                try:
                    await asyncio.shield(controller)
                except asyncio.CancelledError:
                    await controller
                    raise

    upstream = SpeechUpstream()
    return Starlette(
        routes=[
            Route("/v1/audio/speech", upstream, methods=["POST"]),
            Route("/v1/models", upstream, methods=["GET"]),
        ],
        lifespan=lifespan,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tts-url", required=True)
    parser.add_argument("--llm-url", required=True)
    parser.add_argument(
        "--speech-burst-seconds",
        type=float,
        default=SPEECH_BURST_SECONDS,
        help="Maximum duration of each TTS priority window (default: %(default)s)",
    )
    parser.add_argument(
        "--llm-window-seconds",
        type=float,
        default=LLM_WINDOW_SECONDS,
        help="Time for chat decoding between bursts (default: %(default)s)",
    )
    arguments = parser.parse_args()
    try:
        application = create_app(
            arguments.tts_url,
            arguments.llm_url,
            burst_s=arguments.speech_burst_seconds,
            llm_window_s=arguments.llm_window_seconds,
        )
    except ValueError as error:
        parser.error(str(error))
    else:
        uvicorn.run(application, host="127.0.0.1", port=arguments.port)


if __name__ == "__main__":
    main()
