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

TTS_URL = "http://127.0.0.1:8001"
LLM_URL = "http://127.0.0.1:8002"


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


class ProxyHarness:
    def __init__(
        self,
        *,
        tts_status: int = 200,
        control_status: int = 200,
        hold_open: bool = False,
    ) -> None:
        self.speech_requests: list[httpx.Request] = []
        self.controls: list[httpx.Request] = []
        self.streams: list[TTSStream] = []

        def speech(request: httpx.Request) -> httpx.Response:
            self.speech_requests.append(request)
            stream = TTSStream(hold_open=hold_open)
            self.streams.append(stream)
            return httpx.Response(
                tts_status, headers={"X-Sample-Rate": "24000"}, stream=stream
            )

        def control(request: httpx.Request) -> httpx.Response:
            self.controls.append(request)
            return httpx.Response(control_status)

        self.app = create_app(
            TTS_URL,
            LLM_URL,
            burst_s=0.01,
            llm_window_s=0.01,
            tts_transport=httpx.MockTransport(speech),
            llm_transport=httpx.MockTransport(control),
        )

    @property
    def control_paths(self) -> list[str]:
        return [request.url.path for request in self.controls]


def test_speech_forwards_body_and_controls_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "test-control-only")
    proxy = ProxyHarness()
    with TestClient(proxy.app) as client:
        response = client.post(
            "/v1/audio/speech?stream=true",
            json={"model": "tts", "input": "hello", "stream": True},
        )
        assert response.status_code == 200
        assert response.content == b"onetwo"
        assert response.headers["x-sample-rate"] == "24000"
        assert client.get("/v1/models").content == b"onetwo"
        assert client.post("/pause_generation").status_code == 404
    speech, models = proxy.speech_requests
    assert speech.url == f"{TTS_URL}/v1/audio/speech?stream=true"
    assert models.url == f"{TTS_URL}/v1/models"
    assert speech.content == b'{"model":"tts","input":"hello","stream":true}'
    assert speech.headers.get_list("content-length") == [str(len(speech.content))]
    assert all(
        "authorization" not in request.headers for request in proxy.speech_requests
    )
    assert [
        (request.url, json.loads(request.content)) for request in proxy.controls
    ] == [
        (f"{LLM_URL}/pause_generation", {"mode": "in_place"}),
        (f"{LLM_URL}/continue_generation", {"torch_empty_cache": False}),
    ]
    assert all(
        request.headers["authorization"] == "Bearer test-control-only"
        for request in proxy.controls
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_rejected_pause_does_not_try_to_resume(status: int) -> None:
    proxy = ProxyHarness(control_status=status)
    async with (
        asyncio.timeout(1),
        proxy.app.router.lifespan_context(proxy.app) as state,
    ):
        with state["priority"].speech():
            await asyncio.sleep(0)
    assert proxy.control_paths == ["/pause_generation"]


def test_proxy_preserves_tts_error_status() -> None:
    with TestClient(ProxyHarness(tts_status=503).app) as client:
        response = client.post("/v1/audio/speech", json={"input": "hello"})
        assert response.status_code == 503
        assert response.content == b"onetwo"


@pytest.mark.asyncio
async def test_disconnect_closes_tts_stream_and_releases_priority() -> None:
    proxy = ProxyHarness(hold_open=True)
    app = proxy.app
    receiving: asyncio.Queue[Message] = asyncio.Queue()
    receiving.put_nowait({"type": "http.request", "body": b"{}"})
    chunks: list[bytes] = []

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            chunks.append(message["body"])
            receiving.put_nowait({"type": "http.disconnect"})
        else:
            pass

    async with app.router.lifespan_context(app) as state:
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/audio/speech",
            "query_string": b"",
            "headers": [],
            "state": state,
        }
        await asyncio.wait_for(app(scope, receiving.get, send), timeout=1)
        assert chunks == [b"one"]
        assert proxy.streams[0].closed
        assert state["priority"].active == 0
    assert proxy.control_paths == ["/pause_generation", "/continue_generation"]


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
        base_url=LLM_URL, transport=httpx.MockTransport(control)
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
    proxy = ProxyHarness()
    async with proxy.app.router.lifespan_context(proxy.app) as state:
        priority = state["priority"]
        with priority.speech():
            await asyncio.sleep(0.06)
        with priority.speech():
            await asyncio.sleep(0.03)
    assert proxy.control_paths == ["/pause_generation", "/continue_generation"] * 2


@pytest.mark.asyncio
async def test_back_to_back_speech_periods_release_the_first_pause() -> None:
    """A new speech period must not keep the previous period's pause alive."""
    proxy = ProxyHarness()
    async with proxy.app.router.lifespan_context(proxy.app) as state:
        priority = state["priority"]
        with priority.speech():
            await asyncio.sleep(0)
            assert proxy.control_paths == ["/pause_generation"]
        with priority.speech():
            await asyncio.sleep(0)
            assert proxy.control_paths == ["/pause_generation", "/continue_generation"]


def test_proxy_rejects_non_loopback_origins() -> None:
    with pytest.raises(ValueError, match="loopback"):
        create_app(TTS_URL, "http://192.0.2.1:8002")


@pytest.mark.parametrize(
    ("tts_port", "llm_port"), [(80, 0), (0, 80), (80, 65536), (65536, 80)]
)
def test_proxy_rejects_invalid_upstream_ports(tts_port: int, llm_port: int) -> None:
    """Port zero can route control and speech requests to the same HTTP service."""
    with pytest.raises(ValueError, match="port"):
        create_app(f"http://127.0.0.1:{tts_port}", f"http://127.0.0.1:{llm_port}")


@pytest.mark.parametrize(
    ("tts_url", "llm_url"),
    [
        (TTS_URL, TTS_URL),
        (TTS_URL, f"{TTS_URL}/"),
        (TTS_URL, f"{TTS_URL}/?#"),
        ("http://127.0.0.1:80", "http://127.0.0.1"),
        ("http://[0:0:0:0:0:0:0:1]:8001", "http://[::1]:8001"),
    ],
)
def test_proxy_rejects_shared_origin(tts_url: str, llm_url: str) -> None:
    with pytest.raises(ValueError, match="separate"):
        create_app(tts_url, llm_url)
