# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.types import Message

from examples.streaming_cascade.s5000.tts_priority_proxy import (
    SpeechPriority,
    create_app,
)


class ControlTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.url.path, json.loads(request.content or b"{}")))
        return httpx.Response(200, json={"ok": True}, request=request)


class TTSStream(httpx.AsyncByteStream):
    def __init__(self, *, hold_open: bool = False) -> None:
        self.hold_open = hold_open
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"one"
        if self.hold_open:
            await asyncio.Future()
        else:
            await asyncio.sleep(0)
        yield b"two"

    async def aclose(self) -> None:
        self.closed = True


class TTSTransport(httpx.AsyncBaseTransport):
    def __init__(self, status: int = 200, *, hold_open: bool = False) -> None:
        self.requests: list[httpx.Request] = []
        self.streams: list[TTSStream] = []
        self.status = status
        self.hold_open = hold_open

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        stream = TTSStream(hold_open=self.hold_open)
        self.streams.append(stream)
        return httpx.Response(
            self.status,
            headers={"X-Sample-Rate": "24000"},
            stream=stream,
            request=request,
        )


class CountingPriority(SpeechPriority):
    def __init__(self) -> None:
        super().__init__(None, burst_s=0.01, llm_window_s=0.01)
        self.calls: list[str] = []

    async def control(self, path: str, payload: dict[str, str | bool]) -> bool:
        self.calls.append(path)
        return True


def test_speech_forwards_body_and_controls_llm(monkeypatch) -> None:
    tts = TTSTransport()
    llm = ControlTransport()
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "test-control-only")
    control_headers = []

    def respond(request):
        control_headers.append(request.headers.get("authorization"))
        llm.calls.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200)

    app = create_app(
        "http://127.0.0.1:8001",
        "http://127.0.0.1:8002",
        burst_s=0.01,
        llm_window_s=0.001,
        tts_transport=tts,
        llm_transport=httpx.MockTransport(respond),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/speech?stream=true",
            json={"model": "tts", "input": "hello", "stream": True},
        )
        assert response.status_code == 200
        assert response.content == b"onetwo"
        assert response.headers["x-sample-rate"] == "24000"
        assert client.get("/v1/models").content == b"onetwo"
        assert client.post("/pause_generation").status_code == 404
    assert (
        str(tts.requests[0].url) == "http://127.0.0.1:8001/v1/audio/speech?stream=true"
    )
    assert tts.requests[0].content == b'{"model":"tts","input":"hello","stream":true}'
    assert tts.requests[0].headers.get_list("content-length") == [
        str(len(tts.requests[0].content))
    ]
    assert [path for path, _ in llm.calls] == [
        "/pause_generation",
        "/continue_generation",
    ]
    assert llm.calls[0][1] == {"mode": "in_place"}
    assert llm.calls[1][1] == {"torch_empty_cache": False}
    assert control_headers == ["Bearer test-control-only"] * 2
    assert all("authorization" not in request.headers for request in tts.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_rejected_pause_does_not_try_to_resume(status):
    calls = []
    rejected = asyncio.Event()

    def reject(request):
        calls.append(request.url.path)
        rejected.set()
        return httpx.Response(status)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8002", transport=httpx.MockTransport(reject)
    ) as llm:
        priority = SpeechPriority(llm, burst_s=0.01, llm_window_s=0.001)
        with priority.speech():
            controller = asyncio.create_task(priority.run())
            await asyncio.wait_for(rejected.wait(), timeout=1)
            priority.stop()
            await asyncio.wait_for(controller, timeout=1)
        assert calls == ["/pause_generation"]


def test_proxy_preserves_tts_error_status() -> None:
    tts = TTSTransport(status=503)
    app = create_app(
        "http://127.0.0.1:8001",
        "http://127.0.0.1:8002",
        tts_transport=tts,
        llm_transport=ControlTransport(),
    )
    with TestClient(app) as client:
        response = client.post("/v1/audio/speech", json={"input": "hello"})
        assert response.status_code == 503
        assert response.content == b"onetwo"


@pytest.mark.asyncio
async def test_disconnect_closes_tts_stream_and_releases_priority() -> None:
    tts = TTSTransport(hold_open=True)
    llm = ControlTransport()
    app = create_app(
        "http://127.0.0.1:8001",
        "http://127.0.0.1:8002",
        tts_transport=tts,
        llm_transport=llm,
    )
    receiving: asyncio.Queue[Message] = asyncio.Queue()
    sent_pcm = asyncio.Event()
    await receiving.put({"type": "http.request", "body": b"{}", "more_body": False})

    async def send(message: Message) -> None:
        if message.get("body") == b"one":
            sent_pcm.set()
        else:
            pass

    async with app.router.lifespan_context(app) as state:
        request = asyncio.create_task(
            app(
                {
                    "type": "http",
                    "method": "POST",
                    "scheme": "http",
                    "path": "/v1/audio/speech",
                    "query_string": b"",
                    "headers": [],
                    "state": state,
                },
                receiving.get,
                send,
            )
        )
        await asyncio.wait_for(sent_pcm.wait(), timeout=1)
        await receiving.put({"type": "http.disconnect"})
        await asyncio.wait_for(request, timeout=1)
        assert tts.streams[0].closed
        assert state["priority"].active == 0
    assert [path for path, _ in llm.calls] == [
        "/pause_generation",
        "/continue_generation",
    ]


@pytest.mark.asyncio
async def test_cancel_during_pause_resumes_llm() -> None:
    pausing = asyncio.Event()
    resumes = []

    async def control(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/pause_generation":
            pausing.set()
            await asyncio.Future()
        else:
            resumes.append(json.loads(request.content))
        return httpx.Response(200, request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8002", transport=httpx.MockTransport(control)
    ) as llm:
        priority = SpeechPriority(llm, burst_s=1.25, llm_window_s=0.25)
        with priority.speech():
            controller = asyncio.create_task(priority.run())
            await asyncio.wait_for(pausing.wait(), timeout=1)
            controller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await controller
    assert resumes == [{"torch_empty_cache": False}]


@pytest.mark.asyncio
async def test_one_priority_burst_is_granted_per_continuous_speech_period() -> None:
    priority = CountingPriority()
    controller = asyncio.create_task(priority.run())
    try:
        with priority.speech():
            await asyncio.sleep(0.06)
        with priority.speech():
            await asyncio.sleep(0.03)
    finally:
        priority.stop()
        await controller
    assert priority.calls.count("/pause_generation") == 2
    assert priority.calls.count("/continue_generation") >= 2


def test_proxy_rejects_non_loopback_origins() -> None:
    with pytest.raises(ValueError, match="loopback"):
        create_app("http://127.0.0.1:8001", "http://192.0.2.1:8002")


def test_proxy_rejects_shared_origin() -> None:
    with pytest.raises(ValueError, match="separate"):
        create_app("http://127.0.0.1:8001", "http://127.0.0.1:8001")
