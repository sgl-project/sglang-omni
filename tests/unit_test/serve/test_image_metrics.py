# SPDX-License-Identifier: Apache-2.0
"""Image request accounting at the public HTTP boundary."""

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from prometheus_client import CollectorRegistry, values
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sglang_omni.serve.metrics import ImageGenerationMetricsMiddleware
from sglang_omni.serve.stage_routes import StageHttpServer, StageRoutes

IMAGE_PATH = "/v1/images/generations"
REQUESTS = "sglang_omni:image_requests_total"
DURATION_COUNT = "sglang_omni:image_e2e_duration_seconds_count"


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> CollectorRegistry:
    # note (Wes): Keep requests in each test independent even when pytest inherits a multiprocess directory.
    monkeypatch.setattr(values, "ValueClass", values.MutexValue)
    return CollectorRegistry()


def observe(app: ASGIApp, registry: CollectorRegistry) -> ASGIApp:
    middleware = ImageGenerationMetricsMiddleware(app)
    registry.register(middleware.requests)
    registry.register(middleware.duration)
    return middleware


def request_counts(registry: CollectorRegistry) -> dict[str, float]:
    return {
        sample.labels["outcome"]: sample.value
        for metric in registry.collect()
        for sample in metric.samples
        if sample.name == REQUESTS and sample.value
    }


@pytest.mark.asyncio
async def test_image_requests_through_stage_routes(registry: CollectorRegistry) -> None:
    async def generate(request: Request) -> JSONResponse:
        count = (await request.json())["n"]
        if count <= 0:
            return JSONResponse({"detail": "n must be positive"}, status_code=422)
        else:
            return JSONResponse({"data": [{"url": f"/{i}"} for i in range(count)]})

    stage = Starlette(routes=[Route(IMAGE_PATH, generate, methods=["POST"])])
    with tempfile.TemporaryDirectory() as socket_directory:
        socket_path = str(Path(socket_directory) / "images.sock")
        server = StageHttpServer("generation", stage, socket_path)
        front = Starlette(
            routes=[StageRoutes("generation", ["/v1/images"], socket_path)]
        )
        transport = httpx.ASGITransport(app=observe(front, registry))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://omni"
        ) as client:
            server.start(timeout=10)
            try:
                response = await client.post(IMAGE_PATH, json={"n": 2})
                assert response.json()["data"] == [{"url": "/0"}, {"url": "/1"}]
                assert (await client.post(IMAGE_PATH, json={"n": 0})).status_code == 422
                assert (await client.get(IMAGE_PATH)).status_code == 405
                assert (await client.post("/v1/images/edits")).status_code == 404
            finally:
                server.stop(timeout=10)
            assert (await client.post(IMAGE_PATH, json={"n": 1})).status_code == 503

    assert request_counts(registry) == {
        "success": 1,
        "client_error": 1,
        "server_error": 1,
    }
    assert registry.get_sample_value(DURATION_COUNT) == 1


@pytest.mark.parametrize(
    ("failure", "outcome"),
    [
        (BrokenPipeError, "cancelled"),
        (asyncio.CancelledError, "cancelled"),
        (ValueError, "server_error"),
    ],
)
@pytest.mark.asyncio
async def test_incomplete_image_response_preserves_failure(
    failure: type[BaseException], outcome: str, registry: CollectorRegistry
) -> None:
    async def generate(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"part", "more_body": True})
        if failure is BrokenPipeError:
            await send({"type": "http.response.body", "body": b"last"})
        else:
            raise failure()

    async def receive() -> Message:
        return {"type": "http.request", "body": b""}

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body" and not message.get("more_body"):
            raise BrokenPipeError()
        else:
            pass

    app = observe(generate, registry)
    with pytest.raises(failure):
        await app({"type": "http", "method": "POST", "path": IMAGE_PATH}, receive, send)

    assert request_counts(registry) == {outcome: 1}
    assert registry.get_sample_value(DURATION_COUNT) == 0


@pytest.mark.parametrize("delivered", [False, True])
@pytest.mark.asyncio
async def test_disconnect_only_cancels_an_undelivered_image(
    delivered: bool, registry: CollectorRegistry
) -> None:
    async def generate(scope: Scope, receive: Receive, send: Send) -> None:
        clock.monotonic.return_value = 12.0
        if delivered:
            await JSONResponse({"data": []})(scope, receive, send)
        else:
            pass
        clock.monotonic.return_value = 20.0
        assert (await receive())["type"] == "http.disconnect"

    async def disconnected() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        assert registry.get_sample_value(DURATION_COUNT) == 0
        if message["type"] == "http.response.body":
            clock.monotonic.return_value = 15.5
        else:
            pass

    app = observe(generate, registry)
    with patch("sglang_omni.serve.metrics.time") as clock:
        clock.monotonic.return_value = 10.0
        await app(
            {"type": "http", "method": "POST", "path": IMAGE_PATH}, disconnected, send
        )
    assert registry.get_sample_value("sglang_omni:image_e2e_duration_seconds_sum") == (
        5.5 if delivered else 0.0
    )
    assert request_counts(registry) == {"success" if delivered else "cancelled": 1}
    assert registry.get_sample_value(DURATION_COUNT) == int(delivered)
