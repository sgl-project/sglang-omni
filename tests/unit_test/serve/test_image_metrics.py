# SPDX-License-Identifier: Apache-2.0
"""Image request accounting at the public HTTP boundary."""

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, multiprocess
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send

from sglang_omni.serve.metrics import (
    ImageGenerationMetricsMiddleware,
    mount_metrics_route,
)
from sglang_omni.serve.stage_routes import (
    StageHttpServer,
    StageRoutes,
    check_route_ownership,
)

IMAGE_PATH = "/v1/images/generations"
EDIT_PATH = "/v1/images/edits"
REQUESTS = "sglang_omni:image_requests_total"
DURATION_COUNT = "sglang_omni:image_e2e_duration_seconds_count"
ZERO_COUNTS = {
    (path, outcome): 0.0
    for path in (IMAGE_PATH, EDIT_PATH)
    for outcome in ("success", "client_error", "server_error", "cancelled")
}


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CollectorRegistry:
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    return registry


def request_counts(registry: CollectorRegistry) -> dict[tuple[str, str], float]:
    return {
        (sample.labels["path"], sample.labels["outcome"]): sample.value
        for metric in registry.collect()
        for sample in metric.samples
        if sample.name == REQUESTS
    }


def test_metrics_mount_allows_sibling_stage_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage can claim /metrics-extra while /metrics remains available for scraping."""
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    app = FastAPI()
    mount_metrics_route(app)
    with TestClient(app, follow_redirects=False) as client:
        assert client.get("/metrics-extra").status_code == 404
        assert client.get("/metrics").status_code == 200
    check_route_ownership(
        app.routes,
        StageRoutes("stage", ["/metrics-extra"], str(tmp_path / "stage.sock")),
    )


@pytest.mark.asyncio
async def test_image_requests_through_stage_routes(registry: CollectorRegistry) -> None:
    async def generate(request: Request) -> JSONResponse:
        count = (await request.json())["n"]
        if count <= 0:
            return JSONResponse({"detail": "n must be positive"}, status_code=422)
        else:
            return JSONResponse({"data": [{"url": f"/{i}"} for i in range(count)]})

    async def edit(request: Request) -> JSONResponse:
        async with request.form() as form:
            image = form.get("image")
            if isinstance(image, UploadFile):
                return JSONResponse({"data": [{"url": f"/{image.filename}"}]})
            else:
                return JSONResponse({"detail": "image is required"}, status_code=422)

    stage = Starlette(
        routes=[
            Route(IMAGE_PATH, generate, methods=["POST"]),
            Route(EDIT_PATH, edit, methods=["POST"]),
        ]
    )
    with tempfile.TemporaryDirectory() as socket_directory:
        socket_path = str(Path(socket_directory) / "images.sock")
        server = StageHttpServer("generation", stage, socket_path)
        front = Starlette(
            routes=[StageRoutes("generation", ["/v1/images"], socket_path)]
        )
        transport = httpx.ASGITransport(app=ImageGenerationMetricsMiddleware(front))
        assert request_counts(registry) == ZERO_COUNTS
        async with httpx.AsyncClient(
            transport=transport, base_url="http://omni"
        ) as client:
            server.start(timeout=10)
            try:
                edited = await client.post(
                    EDIT_PATH,
                    data={"prompt": "Change the background"},
                    files={"image": ("source.png", b"png", "image/png")},
                )
                assert edited.status_code == 200
                assert edited.json()["data"] == [{"url": "/source.png"}]
                assert request_counts(registry) == ZERO_COUNTS | {
                    (EDIT_PATH, "success"): 1
                }
                assert (
                    registry.get_sample_value(DURATION_COUNT, {"path": EDIT_PATH}) == 1
                )
                response = await client.post(IMAGE_PATH, json={"n": 2})
                assert response.json()["data"] == [{"url": "/0"}, {"url": "/1"}]
                assert (await client.post(IMAGE_PATH, json={"n": 0})).status_code == 422
                assert (await client.get(IMAGE_PATH)).status_code == 405
                assert (await client.post(EDIT_PATH)).status_code == 422
                assert (await client.post("/v1/images/variations")).status_code == 404
            finally:
                server.stop(timeout=10)
            assert (await client.post(IMAGE_PATH, json={"n": 1})).status_code == 503

    assert request_counts(registry) == ZERO_COUNTS | {
        (IMAGE_PATH, "success"): 1,
        (IMAGE_PATH, "client_error"): 1,
        (IMAGE_PATH, "server_error"): 1,
        (EDIT_PATH, "success"): 1,
        (EDIT_PATH, "client_error"): 1,
    }
    assert registry.get_sample_value(DURATION_COUNT, {"path": IMAGE_PATH}) == 1
    assert registry.get_sample_value(DURATION_COUNT, {"path": EDIT_PATH}) == 1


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

    app = ImageGenerationMetricsMiddleware(generate)
    with pytest.raises(failure):
        await app({"type": "http", "method": "POST", "path": IMAGE_PATH}, receive, send)

    assert request_counts(registry) == ZERO_COUNTS | {(IMAGE_PATH, outcome): 1}
    assert registry.get_sample_value(DURATION_COUNT, {"path": IMAGE_PATH}) == 0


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
        assert registry.get_sample_value(DURATION_COUNT, {"path": IMAGE_PATH}) == 0
        if message["type"] == "http.response.body":
            clock.monotonic.return_value = 15.0
        else:
            pass

    app = ImageGenerationMetricsMiddleware(generate)
    with patch("sglang_omni.serve.metrics.time") as clock:
        clock.monotonic.return_value = 10.0
        await app(
            {"type": "http", "method": "POST", "path": IMAGE_PATH}, disconnected, send
        )
    assert registry.get_sample_value(
        "sglang_omni:image_e2e_duration_seconds_sum", {"path": IMAGE_PATH}
    ) == (5.0 if delivered else 0.0)
    assert registry.get_sample_value(
        "sglang_omni:image_e2e_duration_seconds_bucket",
        {"path": IMAGE_PATH, "le": "5.0"},
    ) == int(delivered)
    assert (
        registry.get_sample_value(
            "sglang_omni:image_e2e_duration_seconds_bucket",
            {"path": IMAGE_PATH, "le": "2.0"},
        )
        == 0
    )
    assert request_counts(registry) == ZERO_COUNTS | {
        (IMAGE_PATH, "success" if delivered else "cancelled"): 1
    }
    assert registry.get_sample_value(DURATION_COUNT, {"path": IMAGE_PATH}) == int(
        delivered
    )
